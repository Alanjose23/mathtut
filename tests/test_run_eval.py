import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from receipt_extract.llm_budget import BudgetExceeded

_path = Path(__file__).parents[1] / "evals" / "run_eval.py"
_spec = importlib.util.spec_from_file_location("run_eval", _path)
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)

DOCS = [SimpleNamespace(id=f"d{i}", image=f"img{i}", gold={}, fields=("total",), dayfirst=True)
        for i in range(3)]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Fake data/pipelines; records every extract and OCR call."""
    calls = SimpleNamespace(extract=[], ocr=[])

    def extract(pipeline, image, llm, ocr_text=None):
        calls.extract.append((pipeline, image, ocr_text))
        return SimpleNamespace(receipt=run_eval.Receipt(total="10"), cost_usd=0.001, latency_s=0.5,
                               tokens_in=100, tokens_out=20, error=None)

    def ocr(engine, image):
        calls.ocr.append((engine, image))
        return f"text of {image}"

    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(run_eval.data, "load_split", lambda name, limit=None: iter(DOCS[:limit]))
    monkeypatch.setattr(run_eval.pipelines, "make_llm", lambda model, budget_usd: "llm")
    monkeypatch.setattr(run_eval.pipelines, "extract", extract)
    monkeypatch.setattr(run_eval.pipelines, "ocr", ocr)
    return calls


def raw(tmp_path, name):
    return [json.loads(line) for line in (tmp_path / "raw" / f"{name}.jsonl").read_text().splitlines()]


def test_run_is_resumable(fake, tmp_path):
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "B", "--model", "haiku", "--limit", "2"])
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "B", "--model", "haiku"])
    assert len(fake.extract) == 3
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "B", "--model", "haiku"])
    assert len(fake.extract) == 3  # nothing left to do: zero extract calls
    rows = raw(tmp_path, "cord-dev__B-haiku")
    assert [r["id"] for r in rows] == ["d0", "d1", "d2"]
    assert rows[0]["receipt"]["total"] == "10" and rows[0]["ocr_latency_s"] == 0.0


def test_budget_exceeded_stops_cleanly_and_keeps_rows(fake, tmp_path, monkeypatch, capsys):
    extract = run_eval.pipelines.extract

    def broke_on_third(*args, **kwargs):
        if len(fake.extract) == 2:
            raise BudgetExceeded("Spent $0.25 of $0.25")
        return extract(*args, **kwargs)

    monkeypatch.setattr(run_eval.pipelines, "extract", broke_on_third)
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "B", "--model", "haiku", "--budget", "0.25"])
    assert [r["id"] for r in raw(tmp_path, "cord-dev__B-haiku")] == ["d0", "d1"]
    assert "2 new docs saved" in capsys.readouterr().out


def test_tesseract_text_persisted_and_reused_for_c(fake, tmp_path):
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "C", "--model", "haiku", "--limit", "2"])
    assert fake.ocr == [("tesseract", "img0"), ("tesseract", "img1")]
    assert fake.extract[0] == ("C", "img0", "text of img0")
    ocr_rows = run_eval.read_jsonl(tmp_path / "ocr" / "tesseract__cord-dev.jsonl")
    assert ocr_rows["d0"]["text"] == "text of img0"
    (tmp_path / "raw" / "cord-dev__C-haiku.jsonl").unlink()
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "C", "--model", "haiku", "--limit", "2"])
    assert len(fake.ocr) == 2  # second run read the saved text instead of running Tesseract again
    assert len(fake.extract) == 4


def test_a_uses_paddle_file_and_adds_its_latency(fake, tmp_path):
    for d in DOCS:
        run_eval.append_jsonl(tmp_path / "ocr" / "paddle__cord-dev.jsonl",
                              {"id": d.id, "text": f"paddle {d.id}", "latency_s": 2.0})
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "A", "--model", "open"])
    assert fake.ocr == [] and fake.extract[0] == ("A", "img0", "paddle d0")
    row = raw(tmp_path, "cord-dev__A-open")[0]
    assert row["latency_s"] == 2.5 and row["ocr_latency_s"] == 2.0


def test_a_fails_clearly_without_paddle_ocr(fake):
    with pytest.raises(SystemExit, match="ocr --engine paddle --split cord-dev"):
        run_eval.main(["run", "--split", "cord-dev", "--pipeline", "A", "--model", "haiku"])
    assert fake.extract == [] and fake.ocr == []


def test_ocr_command_skips_done_pages(fake, tmp_path):
    run_eval.main(["ocr", "--engine", "paddle", "--split", "cord-dev", "--limit", "1"])
    run_eval.main(["ocr", "--engine", "paddle", "--split", "cord-dev"])
    assert fake.ocr == [("paddle", "img0"), ("paddle", "img1"), ("paddle", "img2")]
    assert set(run_eval.read_jsonl(tmp_path / "ocr" / "paddle__cord-dev.jsonl")) == {"d0", "d1", "d2"}


def rows(cost, latency, ocr_latency):
    return [{"id": f"d{i}", "error": None, "cost_usd": cost, "latency_s": lat, "ocr_latency_s": ocr_latency}
            for i, lat in enumerate(latency)]


def test_run_stats_latency_percentiles_and_hosted_cost():
    stats = run_eval.run_stats("B", "haiku", rows(0.002, range(1, 21), 0.0), [{"total": 1.0}] * 20, None)
    assert stats["p50_latency_s"] == pytest.approx(10.5)
    assert stats["p95_latency_s"] == pytest.approx(19.05)
    assert stats["usd_per_1k_hosted"] == pytest.approx(2.0)
    assert stats["usd_per_1k_gpu"] == 0.0 and stats["usd_per_1k_total"] == pytest.approx(2.0)
    assert stats["total"] == 1.0 and stats["n"] == 20 and stats["errors"] == 0


def test_run_stats_gpu_cost():
    # A-open: 1 s PaddleOCR + 2 s open model = 3 GPU-seconds/page; at $3.60/h that is $3 per 1,000 pages.
    stats = run_eval.run_stats("A", "open", rows(0.0, [3.0, 3.0], 1.0), [{}, {}], 3.6)
    assert stats["usd_per_1k_gpu"] == pytest.approx(3.0) and stats["usd_per_1k_total"] == pytest.approx(3.0)
    # A with a hosted mapper pays both: PaddleOCR GPU time only, plus the API bill.
    stats = run_eval.run_stats("A", "haiku", rows(0.001, [3.0, 3.0], 1.0), [{}, {}], 3.6)
    assert stats["usd_per_1k_gpu"] == pytest.approx(1.0) and stats["usd_per_1k_total"] == pytest.approx(2.0)
    # C reads with Tesseract on CPU: no GPU part.
    assert run_eval.run_stats("C", "haiku", rows(0.001, [3.0], 1.0), [{}], 3.6)["usd_per_1k_gpu"] == 0.0
    # Without a GPU price, GPU parts are unknown rather than zero.
    stats = run_eval.run_stats("B", "open", rows(0.0, [3.0], 0.0), [{}], None)
    assert stats["usd_per_1k_gpu"] is None and stats["usd_per_1k_total"] is None


def test_score_writes_csv_and_summary(fake, tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(run_eval.data, "load_gold", lambda split: [(d.id, {"total": "10"}) for d in DOCS])
    seen = []

    def score_document(pred, gold, fields, dayfirst=True):
        seen.append(fields)
        ok = float(pred is not None and pred.total == gold["total"])
        return {"total": ok, "all_correct": ok}

    monkeypatch.setattr(run_eval.metrics, "score_document", score_document)
    run_eval.main(["run", "--split", "cord-dev", "--pipeline", "B", "--model", "open", "--limit", "2"])
    failed = {**raw(tmp_path, "cord-dev__B-open")[0], "id": "d2", "receipt": None, "error": "bad"}
    run_eval.append_jsonl(tmp_path / "raw" / "cord-dev__B-open.jsonl", failed)
    run_eval.main(["score"])
    with (tmp_path / "cord-dev__B-open.csv").open() as f:
        table = list(csv.DictReader(f))
    assert [r["total"] for r in table] == ["1.0", "1.0", "0.0"]
    assert table[2]["error"] == "bad" and "tokens_in" in table[0]
    assert seen[0] == run_eval.data.FIELDS["cord"]
    summary = (tmp_path / "summary.md").read_text()
    assert "| B-open | 3 | 1 | 66.7 | 66.7 | 1.00 | n/a | n/a | 0.50 | 0.50 |" in summary


def test_score_doc_matches_load_split_fields_and_date_order(monkeypatch):
    monkeypatch.setattr(run_eval.metrics, "score_document", lambda pred, gold, f, dayfirst: (f, dayfirst))
    row = {"id": "x", "receipt": None}
    assert run_eval.score_doc("own", row, {"total": "1", "date": "3/4/26"}) == (
        ("date", "total"), run_eval.data.OWN_DAYFIRST)
    assert run_eval.score_doc("sroie-test", row, {}) == (run_eval.data.FIELDS["sroie"], True)


def test_calibrate_writes_table(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(run_eval.data, "load_gold", lambda split: [("d0", {"total": "10"})])
    monkeypatch.setattr(run_eval.review, "calibrate_rules", lambda gold: {"missing_total": 0.0, "bad": 0.2})
    monkeypatch.setattr(run_eval.review, "kept_rules", lambda rates: ("missing_total",))
    run_eval.main(["calibrate"])
    text = (tmp_path / "rule_calibration.md").read_text()
    assert "| missing_total | 0.0% | yes |" in text and "| bad | 20.0% | no |" in text


def test_curve_writes_csv(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval.data, "load_gold", lambda split: [(d.id, {"total": "10"}) for d in DOCS])
    monkeypatch.setattr(run_eval.metrics, "score_document", lambda *a: {"all_correct": 1.0})
    monkeypatch.setattr(run_eval.review, "calibrate_rules", lambda gold: {"missing_total": 0.0})
    monkeypatch.setattr(run_eval.review, "kept_rules", lambda rates: ("missing_total",))
    risk_calls = []
    monkeypatch.setattr(run_eval.review, "risk_score",
                        lambda pred, others, rules: risk_calls.append((len(others), rules)) or 0)
    monkeypatch.setattr(run_eval.review, "review_curve", lambda risks, correct: [
        {"threshold": 0, "review_rate": 0.0, "n_auto": len(risks), "auto_accuracy": sum(correct) / 3}])
    for pipeline in "BC":
        run_eval.main(["run", "--split", "cord-dev", "--pipeline", pipeline, "--model", "haiku"])
    run_eval.main(["curve", "--split", "cord-dev", "--primary", "B-haiku"])
    assert risk_calls == [(1, ("missing_total",))] * 3
    with (tmp_path / "review_curve_cord-dev__B-haiku.csv").open() as f:
        assert list(csv.DictReader(f)) == [
            {"threshold": "0", "review_rate": "0.0", "n_auto": "3", "auto_accuracy": "1.0"}]
    with pytest.raises(SystemExit, match="found: B-haiku, C-haiku"):
        run_eval.main(["curve", "--split", "cord-dev", "--primary", "A-opus"])
