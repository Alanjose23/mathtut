# Receipt extraction comparison: three pipelines, three model tiers, one scoreboard

[Live demo: not deployed yet] · [2-minute video: not recorded yet] · [Write-up: not written yet]

The same receipts go through three extraction pipelines on three model tiers. Each gets field accuracy, line-item F1, cost per 1,000 pages and p50/p95 latency. Arithmetic checks and agreement between pipelines then decide which documents a person should review.

## Results

**No measured results yet.** Every number in this repo comes from a run that was actually made. Nothing is estimated and presented as a result. Run the eval (below), then paste `evals/results/summary.md` here.

Planning estimate for one full hosted pass (offline token counts on the real images, not a result):

| Variant | $/1k pages (est.) | Driver |
|---|---|---|
| B (image→JSON), Opus 5.5 | $10.6–20.6 | ~1,378 image tokens/page, plus thinking tokens |
| A or C (text→JSON), Opus 5.5 | $5.7–15.7 | ~870 input tokens/page |
| B, Haiku 5.5 | $0.27–0.52 | |
| A or C, Haiku 5.5 | $0.14–0.39 | |
| Open model (Qwen3-VL) | GPU time only | measured with `throughput` |

All six hosted variants over all ~340 pages come to about $8–18, or $12–27 with the 1.5× buffer the plan calls for. Almost all of that is Opus. Reruns cost nothing because every response is cached.

## How it works

```
                 ┌─ A: PaddleOCR-VL-1.6 (GPU) ─ text ─┐
receipt image ───┼─ C: Tesseract (CPU) ───────── text ─┼─ mapper prompt ─┐
                 └─ B: vision model, image → JSON ─────────────────────────┼─ Receipt (Pydantic, amounts as printed text)
                                                                           │
           Opus 5.5 · Haiku 5.5 · open Qwen3-VL ── TrackedLLM (cache, cost, budget)
                                                                           │
             score vs gold ── arithmetic checks + pipeline agreement ── review queue / review curve
```

- **One schema, amounts as printed text.** Models copy `43.636` as printed. `metrics.parse_amount` normalizes every pipeline's output the same way, so the eval measures reading, not each model's guess about number formats.
- **A and C share one mapper prompt.** The only difference between them is how the text was read, which makes C (Tesseract) the "what did we gain?" baseline.
- **Every model call goes through `TrackedLLM`.** It caches by a hash of the full request, records cost and stops at a budget. Reruns are free and identical, which also stands in for temperature 0 (the current Claude API rejects `temperature`).
- **Raw outputs are saved as JSONL keyed by document id.** Scoring never needs the GPU or the API again. Runs resume and refuse to mix rows from different prompt or model settings.
- **Review routing.** Arithmetic rules were calibrated on gold labels first, and rules that fail more than 5% of correct receipts were dropped. A document is risky when a kept rule fails or another pipeline disagrees on the total. The review curve shows accuracy on auto-accepted documents as more go to review.

## Run it yourself

```bash
uv sync                                    # Python ≥3.11; tests need no network or API key
uv run pytest -q
ant auth login                             # or export ANTHROPIC_API_KEY=...
uv run python evals/run_eval.py run --split cord-dev --pipeline C --model haiku --limit 10 --budget 0.10
```

The demo needs Tesseract (`apt install tesseract-ocr`) and runs with `uv run uvicorn app.main:app`. Settings:

| Variable | Default | What it does |
|---|---|---|
| `DEMO_MODEL` | `haiku` | model for all three columns |
| `DEMO_DAILY_BUDGET_USD` | `2.00` | daily spending cap |
| `PADDLE_BASE_URL` | unset | enables column A |
| `DEMO_REVIEW_TOKEN` | unset | enables the review queue |

Docker: `docker build -t receipt-demo . && docker run --tmpfs /tmp:size=256m -p 8000:8000 -e ANTHROPIC_API_KEY receipt-demo`.

## Evaluation

| Split | Source | Docs | Scored fields |
|---|---|---|---|
| `cord-dev` (development only) | CORD v2 validation, CC BY 4.0 | 100 | line items, subtotal, tax, total |
| `cord-test` | CORD v2 test | 100 | line items, subtotal, tax, total |
| `sroie-test` | SROIE test via `jsdnrs/ICDAR2019-SROIE` (pinned) | 100 | company, address, date, total |
| `own` | my own receipts (contamination check) | 30–50 | every labeled field |

**Metrics:**
- Amounts: exact match after `parse_amount`.
- Company and address: exact match after normalization, plus an ANLS-style soft score.
- Dates: exact match after normalization (SROIE is day-first).
- Line items: one-to-one Hungarian matching with name similarity ≥ 0.8 and the exact amount.
- Whole document: every scored field correct.
- Cost per 1,000 pages: hosted from token counts; self-hosted from GPU price ÷ measured pages per hour.

**Reproduce:**
```bash
uv run python evals/run_eval.py calibrate --split cord-dev                         # rules vs gold labels
uv run python evals/run_eval.py run --split cord-test --pipeline B --model opus --budget 10
uv run python evals/run_eval.py ocr --engine paddle --split cord-test               # GPU session (pipeline A)
uv run python evals/run_eval.py throughput --stage paddle --split cord-test --concurrency 8
uv run python evals/run_eval.py score --gpu-usd-per-hour 0.80                      # CSVs + summary.md
uv run python evals/run_eval.py curve --split cord-test --primary B-opus           # review curve
```
GPU session: `vllm serve PaddlePaddle/PaddleOCR-VL-1.6 --trust-remote-code` (set `PADDLE_BASE_URL`) and a small Qwen3-VL (set `OPEN_BASE_URL`, `OPEN_MODEL`). Set `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` to log each run to MLflow.

**Known limitations:**
- PaddleOCR-VL is called with its element-level `OCR:` prompt on the whole receipt, without the layout model. This is untested against a live server.
- CORD labels no dates, so the date rule is uncalibrated.
- `parse_amount` reads `x.xxx` as thousands, which is right for rupiah and wrong for 3-decimal currencies.
- SROIE's license could not be confirmed, so its manifest is built locally and not committed.

## How I used AI

The code was written by Claude Code agents working from a build guide and an interface contract:
- Five agents built metrics, data, pipelines, the eval runner and the demo in parallel.
- Three reviewer agents audited cost, waste and correctness.
- Fixer agents applied the confirmed findings.

**How it was checked:**
- 100+ offline unit tests.
- Gold labels scored against themselves: all 300 CORD and SROIE documents get every field right.
- Single-field perturbations each fail exactly the field they touch.
- Every CORD gold amount was run through the parser.
- The Docker image was built and smoke-tested.

**Not yet verified:** any live model call. *Before publishing: rewrite this section in your own words, saying what you rewrote and what you can explain without notes.*

## What I'd do next

- LoRA-tune a small VLM on the 800 CORD training receipts and compare it with pipeline B.
- Run the PaddleOCR doc_parser pipeline (layout + recognition) instead of whole-page `OCR:`.
- Add service-charge and discount fields, so the subtotal + tax = total check can come back.
