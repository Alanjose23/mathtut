"""Public demo: one receipt through pipelines A, B and C side by side, plus a review queue.

Safety rules (build guide §1.6): uploads stay in memory, per-IP rate limit, daily spending cap,
no client-controlled model parameters, logs without receipt contents.
"""

import asyncio
import io
import json
import logging
import os
import secrets
import shutil
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from receipt_extract import metrics, pipelines
from receipt_extract.llm_budget import BudgetExceeded
from receipt_extract.schema import Receipt

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

MODEL = os.environ.get("DEMO_MODEL", "haiku")
DAILY_BUDGET = float(os.environ.get("DEMO_DAILY_BUDGET_USD", "2.00"))
BUDGET_MESSAGE = "The demo's daily budget is used up; try again tomorrow."
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 25_000_000  # a 24 MP phone photo fits; decoded RGB stays under 75 MB
RATE_LIMIT, RATE_WINDOW_S = 10, 3600
QUEUE_MAX = 20  # unreviewed images held in memory: at most 20 x 5 MB
DATA_DIR = Path("data")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Receipt extraction demo")

# shortcut: one entry per client IP until restart, per process; use Redis if scaled out
_hits: dict[str, deque] = defaultdict(deque)
_queue: OrderedDict[str, dict] = OrderedDict()  # review id -> image bytes + results, memory only
_llms: dict = {}  # column -> TrackedLLM; one each because shelve is not safe to share across threads
_column_locks = {col: threading.Lock() for col in "ABC"}  # concurrent requests take turns per column
_day = {"date": None}


def allow(ip: str) -> bool:
    """Sliding window. The IP is request.client.host, which uvicorn rewrites from X-Forwarded-For
    only when the proxy is listed in FORWARDED_ALLOW_IPS (default: localhost only)."""
    now, hits = time.monotonic(), _hits[ip]
    while hits and hits[0] <= now - RATE_WINDOW_S:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        return False
    hits.append(now)
    return True


def spent_today() -> float:
    today = datetime.now(UTC).date()
    if _day["date"] != today:
        _day["date"] = today
        _llms.clear()  # fresh TrackedLLMs start at $0 spent
        for f in DATA_DIR.glob("demo_llm_cache_*"):
            f.unlink()  # cached model answers contain receipt text: keep them one UTC day at most
    # shortcut: requests already running can overshoot the cap by one call per column;
    # fine at the pipelines' fixed max_tokens, add a reservation if the model gets pricier
    return sum(llm.spent for llm in list(_llms.values()))


def open_image(data: bytes) -> tuple[Image.Image, str]:
    """Trust boundary: only real JPEG/PNG files of sane dimensions get past here."""
    fmt = pixels = None
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt, pixels = probe.format, probe.width * probe.height
            probe.verify()
    except Image.DecompressionBombError:
        pixels = MAX_PIXELS + 1
    except Exception:  # Pillow raises many types on hostile input; all mean "not an image we accept"
        fmt = None
    if pixels and pixels > MAX_PIXELS:
        raise HTTPException(413, f"The image is too large (more than {MAX_PIXELS // 1_000_000} megapixels).")
    if fmt not in ("JPEG", "MPO", "PNG"):  # MPO is the JPEG variant many phone cameras write
        raise HTTPException(415, "Upload a JPEG or PNG image.")
    try:
        # verify() leaves the file unusable, so decode again; load now so the columns only ever read it
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(415, "The image could not be decoded.") from None
    return image, "image/png" if fmt == "PNG" else "image/jpeg"


def run_column(col: str, image: Image.Image) -> dict:
    if col == "A" and not os.environ.get("PADDLE_BASE_URL"):
        return {"pipeline": col, "skipped": "not configured on this server"}
    if col == "C" and shutil.which("tesseract") is None:
        return {"pipeline": col, "skipped": "Tesseract is not installed on this server"}
    with _column_locks[col]:
        try:
            if col not in _llms:
                DATA_DIR.mkdir(exist_ok=True)
                _llms[col] = pipelines.make_llm(MODEL, DAILY_BUDGET, str(DATA_DIR / f"demo_llm_cache_{col}"))
            ex = pipelines.extract(col, image, _llms[col])
        except BudgetExceeded:
            raise
        except Exception as e:  # one broken column must not take down the other two
            log.warning("pipeline=%s error=%s", col, type(e).__name__)
            return {"pipeline": col, "error": f"extraction failed ({type(e).__name__})"}
    # ex.error can quote the model's output, i.e. receipt contents: log only that it happened
    log.info("pipeline=%s cost_usd=%.6f latency_s=%.2f error=%s", col, ex.cost_usd, ex.latency_s,
             "extraction_failed" if ex.error else None)
    return {"pipeline": col, "receipt": ex.receipt.model_dump() if ex.receipt else None,
            "problems": metrics.validation_problems(ex.receipt) if ex.receipt else {},
            "error": ex.error, "cost_usd": ex.cost_usd, "latency_s": ex.latency_s}


def require_reviewer(authorization: str = Header("")):
    """The queue shows other people's uploads and writes training labels, so it needs a token."""
    token = os.environ.get("DEMO_REVIEW_TOKEN")
    if not token:
        raise HTTPException(403, "The review queue is disabled on this server (DEMO_REVIEW_TOKEN not set).")
    if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(403, "Wrong reviewer token.")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/extract")
async def extract_receipt(request: Request):
    """Body: the raw image bytes. Read into memory, never spooled to disk like multipart uploads are."""
    if not allow(request.client.host):
        raise HTTPException(429, f"Rate limit: at most {RATE_LIMIT} receipts per hour from one address. "
                                 "Try again later.")
    if spent_today() >= DAILY_BUDGET:
        raise HTTPException(503, BUDGET_MESSAGE)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "The image is larger than 5 MB.")
    data = bytes(data)
    image, media_type = open_image(data)
    try:
        columns = await asyncio.gather(*(run_in_threadpool(run_column, col, image) for col in "ABC"))
    except BudgetExceeded:
        raise HTTPException(503, BUDGET_MESSAGE) from None

    reasons = [f"{c['pipeline']}: {msg}" for c in columns for msg in c.get("problems", {}).values()]
    totals = {metrics.parse_amount(c["receipt"]["total"]) for c in columns if c.get("receipt")}
    if len(totals) > 1:
        reasons.append("the pipelines disagree on the total")
    review_id = None
    if reasons and os.environ.get("DEMO_REVIEW_TOKEN"):  # no reviewer configured: keep no image at all
        review_id = uuid.uuid4().hex
        _queue[review_id] = {"image": data, "media_type": media_type, "reasons": reasons, "columns": columns}
        while len(_queue) > QUEUE_MAX:
            _queue.popitem(last=False)  # bounded memory: the oldest unreviewed receipt is dropped
    return {"columns": columns, "reasons": reasons, "review_id": review_id}


@app.get("/api/review", dependencies=[Depends(require_reviewer)])
async def review_queue():
    return [{"id": i, "reasons": it["reasons"], "columns": it["columns"]} for i, it in _queue.items()]


@app.get("/api/review/{item_id}/image", dependencies=[Depends(require_reviewer)])
async def review_image(item_id: str):
    if item_id not in _queue:
        raise HTTPException(404, "Not in the review queue.")
    item = _queue[item_id]
    return Response(item["image"], media_type=item["media_type"],
                    headers={"X-Content-Type-Options": "nosniff"})


@app.post("/api/review/{item_id}", dependencies=[Depends(require_reviewer)])
async def save_review(item_id: str, receipt: Receipt):
    """Async on purpose: every queue change runs on the event loop thread, so no lock is needed."""
    if item_id not in _queue:
        raise HTTPException(404, "Not in the review queue (already reviewed, or dropped when it was full).")
    path = DATA_DIR / "review_labels.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:  # same {"id", "gold"} shape as the eval manifests
        f.write(json.dumps({"id": item_id, "gold": receipt.model_dump()}, ensure_ascii=False) + "\n")
    del _queue[item_id]  # only after the label is safely written; the image goes with it
    return {"saved": item_id}
