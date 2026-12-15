import io
import json
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main  # noqa: E402
from receipt_extract import pipelines
from receipt_extract.llm_budget import BudgetExceeded, TrackedLLM
from receipt_extract.schema import Receipt

TOKEN = {"Authorization": "Bearer s3cret"}
# B misses the total (a failed check) and C disagrees with A on it: this receipt gets flagged.
FLAGGED = {"A": Receipt(total="10.00"), "B": Receipt(merchant_name="Shop"), "C": Receipt(total="12.00")}
CLEAN = {col: Receipt(total="10.00") for col in "ABC"}


def png(size=(60, 40), mode="RGB", fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size).save(buf, fmt)
    return buf.getvalue()


def files_under(path: Path) -> list[str]:
    return sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # data/ (cache, labels) resolves here
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))  # catches any spooled temp file
    for state in (main._hits, main._queue, main._llms):
        state.clear()
    main._day["date"] = None
    monkeypatch.setenv("PADDLE_BASE_URL", "http://paddle.invalid")
    monkeypatch.setenv("DEMO_REVIEW_TOKEN", "s3cret")
    monkeypatch.setattr(main.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(pipelines, "make_llm", lambda model, budget, cache_file: SimpleNamespace(spent=0.0))
    receipts = dict(FLAGGED)
    monkeypatch.setattr(pipelines, "extract",
                        lambda col, image, llm: pipelines.Extraction(receipts[col], 0.001, 0.5, 100, 50))
    c = TestClient(main.app)
    c.receipts = receipts  # tests swap what the fake pipelines return
    return c


def test_upload_shows_three_columns_with_failed_checks_cost_and_time(client):
    r = client.post("/api/extract", content=png())
    assert r.status_code == 200
    body = r.json()
    assert [c["pipeline"] for c in body["columns"]] == ["A", "B", "C"]
    assert body["columns"][1]["problems"] == {"missing_total": "missing total"}
    assert body["columns"][0]["receipt"]["total"] == "10.00"
    assert all(c["cost_usd"] == 0.001 and c["latency_s"] == 0.5 for c in body["columns"])
    assert body["reasons"] == ["B: missing total", "the pipelines disagree on the total"]
    assert client.get("/").text.count("Don't upload receipts with personal information") == 1


def test_unconfigured_or_broken_columns_do_not_fail_the_request(client, monkeypatch):
    monkeypatch.delenv("PADDLE_BASE_URL")
    monkeypatch.setattr(main.shutil, "which", lambda name: None)

    def boom(col, image, llm):
        raise RuntimeError("no API key")

    monkeypatch.setattr(pipelines, "extract", boom)
    r = client.post("/api/extract", content=png())
    assert r.status_code == 200
    a, b, c = r.json()["columns"]
    assert a["skipped"] == "not configured on this server"
    assert b["error"] == "extraction failed (RuntimeError)"
    assert "Tesseract" in c["skipped"]


@pytest.mark.parametrize("data, status", [
    (b"not an image", 415),
    (png(fmt="GIF"), 415),
    (png()[:-30], 415),  # truncated PNG
    (b"\xff" * (5 * 1024 * 1024 + 1), 413),
    (png(size=(6000, 5000), mode="1"), 413),  # 30 MP: tiny file, huge when decoded
])
def test_rejects_bad_uploads(client, data, status):
    r = client.post("/api/extract", content=data)
    assert r.status_code == status
    assert r.json()["detail"]


def test_rate_limit_per_address(client, monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT", 2)
    assert [client.post("/api/extract", content=png()).status_code for _ in range(3)] == [200, 200, 429]
    assert "Rate limit" in client.post("/api/extract", content=png()).json()["detail"]
    assert main.allow("203.0.113.9")  # another address has its own window


def test_rate_limit_forgets_idle_addresses(client):
    main._hits["198.51.100.1"] = deque([time.monotonic() - main.RATE_WINDOW_S - 1])
    assert main.allow("203.0.113.9")
    assert list(main._hits) == ["203.0.113.9"]


def test_large_images_are_shrunk_before_the_pipelines(client, monkeypatch):
    sizes = []
    monkeypatch.setattr(pipelines, "extract", lambda col, image, llm: sizes.append(image.size) or
                        pipelines.Extraction(Receipt(total="1"), 0, 0, 0, 0))
    assert client.post("/api/extract", content=png(size=(5000, 100))).status_code == 200
    assert sizes == [(4096, 82)] * 3


def test_daily_budget_shared_by_all_columns_and_reset_each_day(client, monkeypatch):
    monkeypatch.setattr(main, "DAILY_BUDGET", 2.0)
    monkeypatch.setattr(pipelines, "make_llm", lambda model, budget, cache_file: SimpleNamespace(spent=0.7))
    assert client.post("/api/extract", content=png()).status_code == 200  # 3 x $0.70 = $2.10 spent
    r = client.post("/api/extract", content=png())
    assert r.status_code == 503
    assert r.json()["detail"] == "The demo's daily budget is used up; try again tomorrow."
    main._day["date"] = date(2000, 1, 1)  # a new UTC day
    assert client.post("/api/extract", content=png()).status_code == 200


def test_concurrent_uploads_overshoot_the_cap_by_at_most_one_call_per_column(client, monkeypatch):
    # The reviewed scenario: $0.50 calls, a $2 cap, 10 uploads at once (it used to end at $6.00).
    monkeypatch.setattr(main, "DAILY_BUDGET", 2.0)

    def slow_call(**request):
        time.sleep(0.5)  # long enough for all 10 requests to arrive while the first ones run
        return "{}", 1_000_000, 0

    monkeypatch.setattr(pipelines, "make_llm",
                        lambda model, budget, cache_file: TrackedLLM(slow_call, 0.5, 0, budget, cache_file))

    def extract(col, image, llm):
        r = llm(col=col, upload=uuid.uuid4().hex)  # a fresh request each time: no cache hits
        return pipelines.Extraction(Receipt(total="10.00"), r["cost_usd"], r["latency_s"], 0, 0)

    monkeypatch.setattr(pipelines, "extract", extract)
    with TestClient(main.app) as c, ThreadPoolExecutor(10) as pool:  # one event loop, like uvicorn
        responses = list(pool.map(lambda _: c.post("/api/extract", content=png()), range(10)))
    assert {llm.budget for llm in main._llms.values()} == {2.0 / 3}
    assert sum(llm.spent for llm in main._llms.values()) <= 2.0 + 3 * 0.5
    assert 200 in [r.status_code for r in responses]
    assert "busy" in " ".join(r.json().get("detail", "") for r in responses)


def test_startup_deletes_cached_receipt_text(client, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/demo_llm_cache_A.db").write_text("receipt text")
    with TestClient(main.app):
        assert files_under(tmp_path) == []


def test_a_failed_column_sends_the_receipt_to_review(client, monkeypatch):
    def extract(col, image, llm):
        if col == "A":
            raise TimeoutError
        return pipelines.Extraction(Receipt(total="10.00"), 0.001, 0.5, 100, 50)  # B and C agree

    monkeypatch.setattr(pipelines, "extract", extract)
    body = client.post("/api/extract", content=png()).json()
    assert body["reasons"] == ["A: extraction failed"] and body["review_id"]


def test_budget_exceeded_inside_a_pipeline_returns_503(client, monkeypatch):
    def broke(col, image, llm):
        raise BudgetExceeded("Spent $2.00 of $2.00")

    monkeypatch.setattr(pipelines, "extract", broke)
    r = client.post("/api/extract", content=png())
    assert r.status_code == 503
    assert "daily budget" in r.json()["detail"]


def test_flagged_receipt_is_reviewed_into_a_label_and_its_image_dropped(client, tmp_path):
    image = png()
    review_id = client.post("/api/extract", content=image).json()["review_id"]
    assert review_id
    assert files_under(tmp_path) == []  # the upload left nothing on disk

    assert client.get("/api/review").status_code == 403
    assert client.get("/api/review", headers={"Authorization": "Bearer wrong"}).status_code == 403
    [item] = client.get("/api/review", headers=TOKEN).json()
    assert item["id"] == review_id and "B: missing total" in item["reasons"]
    img = client.get(f"/api/review/{review_id}/image", headers=TOKEN)
    assert img.content == image and img.headers["content-type"] == "image/png"

    corrected = {"merchant_name": "Shop", "total": "10.00",
                 "line_items": [{"description": "Tea", "quantity": "1", "amount": "10.00"}]}
    assert client.post(f"/api/review/{review_id}", json=corrected, headers=TOKEN).status_code == 200
    assert files_under(tmp_path) == ["data/review_labels.jsonl"]
    [line] = (tmp_path / "data/review_labels.jsonl").read_text().splitlines()
    saved = json.loads(line)
    assert saved["id"] == review_id
    assert saved["gold"] == Receipt.model_validate(corrected).model_dump()
    assert saved["source"] == "demo-review"
    assert main._queue == {}
    assert client.get(f"/api/review/{review_id}/image", headers=TOKEN).status_code == 404
    assert client.post(f"/api/review/{review_id}", json=corrected, headers=TOKEN).status_code == 404


def test_clean_receipts_and_disabled_review_keep_no_image(client, monkeypatch):
    client.receipts.update(CLEAN)
    body = client.post("/api/extract", content=png()).json()
    assert body["reasons"] == [] and body["review_id"] is None

    client.receipts.update(FLAGGED)
    monkeypatch.delenv("DEMO_REVIEW_TOKEN")
    body = client.post("/api/extract", content=png()).json()
    assert body["reasons"] and body["review_id"] is None
    assert main._queue == {}
    assert "disabled" in client.get("/api/review", headers=TOKEN).json()["detail"]


def test_queue_drops_the_oldest_image_when_full(client, monkeypatch):
    monkeypatch.setattr(main, "QUEUE_MAX", 2)
    ids = [client.post("/api/extract", content=png()).json()["review_id"] for _ in range(3)]
    assert list(main._queue) == ids[1:]
