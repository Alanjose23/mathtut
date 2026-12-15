# Decisions

One entry per real choice. Format: context, options, choice and reason, and what would change my mind.

## 2026-12-14: Amounts stay as printed text
Context: Pipelines format numbers differently, and CORD amounts look like `43.636` (rupiah thousands) or `30,000`.
Options: (A) ask each model for numbers; (B) keep the printed text and normalize it in code.
Chose: B. If each model "helpfully" converted `43.636`, the eval would measure its guesses about number formats, not its reading. `metrics.parse_amount` normalizes every pipeline's output the same way.
Would change if: a dataset mixed 3-decimal currencies with thousands separators, where the text alone can't tell which it is. The schema would then need a currency field.

## 2026-12-14: Score only the fields each dataset labels
Context: SROIE labels company, address, date and total. CORD labels line items, subtotal, tax and total.
Chose: score per dataset (`data.FIELDS`). A field with no gold label can't be right or wrong, and scoring it would punish pipelines for reading correctly.
Would change if: the missing fields get labeled (the own-receipts set labels every field).

## 2026-12-14: Determinism comes from the response cache, not temperature 0
Context: The build guide says to run evals at temperature 0. The current Claude API rejects `temperature`, `top_p` and `top_k` with a 400, and Opus 5.5 thinking can't be turned off.
Options: (A) pin an older model that accepts temperature; (B) drop temperature and rely on `TrackedLLM`'s cache.
Chose: B. The first answer is cached under a hash of the full request, so reruns are free and identical. The open model still runs at temperature 0. One consequence: the guide's "repeats" factor is 1, because a repeat hits the cache.
Would change if: run-to-run variance mattered for a claim. Then add a repeat index to the request and report the spread.

## 2026-12-14: Three model tiers, one open VLM for both roles
Context: The guide asks for a frontier hosted model, a cheaper hosted model from the same provider, and a current small open model.
Chose: `claude-opus-5-5` ($4/$20 per 1M tokens), `claude-haiku-5-5` ($0.10/$0.50), and one small Qwen3-VL (default `Qwen/Qwen3-VL-4B-Instruct`) behind an OpenAI-compatible endpoint. The same open VLM does both mapping (A, C) and image→JSON (B), so the GPU session loads one model.
Would change if: the small VLM maps OCR text clearly worse than a text-only model of the same size. Then add a text model as a fourth tier for A and C.

## 2026-12-14: Effort "low", `max_tokens` 4096
Context: Opus 5.5 and Haiku 5.5 default to effort "medium", and thinking tokens are billed as output. Thinking tokens dominate the uncertainty in Opus cost: each 100 tokens adds about $0.68 per 340-page run.
Chose: effort "low" (copying printed fields into a schema is a simple task). `max_tokens` 4096: the longest gold JSON is about 300 tokens. A runaway answer costs $0.08 on Opus instead of $0.32 at 16k, and a repetition loop on the open model can't eat minutes of GPU time. Both values are part of `config_id`, so changing them can't silently mix results.
Would change if: a 10-item pilot at "medium" scores clearly higher on dev, or any answer stops at `max_tokens`.

## 2026-12-14: No server-side refusal fallbacks
Context: The Claude API offers `fallbacks`, which re-run a refused request on another model inside the same call.
Chose: count a refusal as a failed extraction (scored 0). In an eval, a fallback silently puts another model's answer in this model's row. Refusals and `max_tokens` stops travel through `TrackedLLM` as a `STOPPED: <reason>` text, so their tokens are still counted and cached.
Would change if: the demo (not the eval) started seeing refusals. The demo could enable fallbacks and log which model answered.

## 2026-12-14: Structured-output schema = `anthropic.transform_schema(Receipt)` for every model
Context: Structured outputs need `additionalProperties: false` and a limited subset of JSON Schema, while Pydantic's raw schema has defaults and titles.
Chose: the SDK's public `transform_schema`, which is the same transform `messages.parse` uses. The same dict goes to the open model's `response_format`, and every answer is still validated with `Receipt.model_validate_json`. A test pins the schema's hash, so a dependency upgrade that would change every cache key (and re-pay a whole pass) fails CI first.
Would change if: the open server rejects `$ref`; then inline `LineItem`.

## 2026-12-14: Images capped at 1568 px on the long edge
Context: Opus 5.5 and Haiku 5.5 accept up to 2576 px. Measured on the real CORD and SROIE images, 1568 px costs about 1,378 image tokens per page.
Options: 1092, 1200, 1568, 2576.
Chose: 1568. Going down to 1092 saves at most $0.72 per Opus run. 20% of CORD images are already shrunk to 0.38×, and many have a short edge under 600 px, so small print is at risk.
Would change if: a pilot on the 10 tallest receipts shows 2576 reads better.

## 2026-12-14: No Batch API and no prompt caching
Context: Batches cost 50% less. The shared prompt prefix is only about 600–700 tokens.
Chose: neither. Batching would save $4–9 per full pass but needs about 50 lines plus a separate synchronous sample for p50/p95 latency. That only pays off with three or more full Opus passes, and the cache makes reruns free anyway. Prompt caching would save about $0.70 per run and distort the latency measurements.
Would change if: the prompt starts changing between full Opus passes.

## 2026-12-14: Data: pinned parquet files via `huggingface_hub` + `pyarrow`, not `datasets`
Context: `datasets` 5.2 downloads every split (CORD's train split is 1.8 GB) and makes a second Arrow copy, on a nearly full disk.
Chose: `hf_hub_download` of only the needed parquet files at pinned revisions (about 667 MB for all three splits). Gold labels are frozen into `evals/datasets/*.jsonl`, with the row index used to find each image.
Would change if: memory became a problem (a split's image column is about 240 MB in RAM). Then read row groups on demand.

## 2026-12-14: SROIE from `jsdnrs/ICDAR2019-SROIE`, manifest kept out of git
Context: The guide's mirror `Voxel51/scanned_receipts` holds only the SROIE training split. The original competition site needs registration, and its license page couldn't be fetched.
Chose: `jsdnrs/ICDAR2019-SROIE` at a pinned revision, test split. I excluded the 14 labels the mirror's maintainer added, then took the first 100 by sorted key. Because the license is unconfirmed, the manifest is built locally on first use and ignored by git.
Would change if: the CC BY 4.0 grant is confirmed. Then commit the manifest with attribution.

## 2026-12-14: Own receipts are month-first, EXIF-rotated, and their images stay out of git
Chose: `OWN_DAYFIRST = False` (the author is in North America). Photos are rotated by their EXIF tag on load. Labels that use unknown field names are rejected.
Would change if: the receipts are day-first (one constant).

## 2026-12-14: `parse_amount` handles real CORD formats
Context: On CORD gold, 11 of 881 amount strings didn't parse (`Rp. 35.000`, `Rp.118.000`).
Chose: drop a separator that follows a letter (`Rp.`). Read a trailing `-`, `,-` or `.-` as "no cents", not as negative. Read a leading `-` or `(` as negative, spaces as thousands separators, and `.50` as 0.50. A bare `-` stays None, because CORD prints it for "no tax". After the fix, 2 of 889 gold strings are unparseable, both of them that bare `-`.
Would change if: a dataset with 3-decimal currencies or trailing-minus negatives is added.

## 2026-12-14: `cord_gold` includes priced sub-items as line items
Context: CORD nests add-ons under a menu item. Priced add-ons (`PEARL (R) 4,000`) are printed and charged, and the subtotal only adds up with them included. Zero-priced subs are options.
Chose: sub-items with a name and a non-zero price become their own line items. A name split into a list is joined. `itemsubtotal` is used when an item has no `price`.
Would change if: the mapper prompt told models to fold add-ons into the parent item's amount.

## 2026-12-14: Validation rules calibrated on CORD dev gold; subtotal + tax = total dropped
Context: The guide says to run the rules on gold labels first and drop any that fail on more than about 5% of correct receipts. Rates on dev gold before any refinement: missing total 2%, items vs subtotal 7%, subtotal + tax = total 17%.
Chose:
- Items now pass if they add up to the subtotal or the total, within max(0.01, 0.1%). Two of the failures were tax-inclusive prices and one was a rounding difference. That brought the rule to 1% on dev.
- Subtotal + tax = total still failed 15% after refinement, mostly from service charges (12 of 15), which `Receipt` has no field for. A tolerance band wide enough to absorb them would only catch gross errors, so the rule was deleted. On test gold (checked, not tuned): 5% / 3% / 15%.
- The kept rules are missing total, items vs subtotal, and unreadable date. The date rule's 0% is meaningless, because CORD labels no dates.
Would change if: `Receipt` gained service-charge and discount fields.

## 2026-12-14: Line-item matching maximizes correct pairs first
Context: Pairing by name similarity alone ties on repeated names (`Kopi Susu` at 19.000 and 38.000). Four of 200 CORD gold receipts scored F1 below 1 against themselves, depending only on item order.
Chose: the Hungarian algorithm maximizes `sim.size × match + similarity`. One correct pair must outweigh any total of similarities: with a weight of 2, a 16-item chain still loses a match, and a test covers that case.
Would change if: never. This is a correctness fix.

## 2026-12-14: Review risk = failed kept rules + pipelines disagreeing on the total
Context: The review curve needs an ordering of documents, not just a yes/no flag.
Chose: risk = the number of failed kept rules + the number of other pipelines whose total differs. A failed extraction counts as disagreeing, and gets the maximum risk when it's the primary. Rules are always calibrated on cord-dev gold, never on the split being measured.
Would change if: per-field confidence becomes available from the models.

## 2026-12-14: Eval runs are resumable, settings-checked, and timed one page at a time
Context: Raw outputs are saved per document, so scoring never needs the GPU or the API again.
Chose:
- Every raw row carries `config_id`, a hash of the prompts, model id, effort, `max_tokens` and schema. `run` refuses to append to a file written with other settings, and `score` refuses a file that mixes them.
- The summary shows coverage (`n/N`) and lists incomplete runs as not final.
- The cache lives in `evals/results/llm_cache`, whatever directory the script is run from.
- p50/p95 latency comes from sequential single-page calls.
- GPU cost per 1,000 pages uses the best measured `throughput` (hourly price ÷ pages per hour × 1,000), and falls back to batch-1 latency, labeled as such.
Would change if: the open model's text-mapping throughput needs its own figure. Today it reuses the image-call figure, which overstates A-open and C-open.

## 2026-12-14: Demo: in-memory uploads, token-gated review, hard daily cap
Context: The guide asks for a public demo with rate limits, a spending cap and no stored uploads.
Chose:
- The upload is the raw request body, because multipart files over 1 MB get spooled to disk.
- Pillow checks format and pixel count, and images are scaled down to 4096 px.
- At most 2 extractions run at once; beyond that, the server answers "busy" (503).
- 10 uploads per IP per hour. Uvicorn takes the client IP from `X-Forwarded-For` only when the request comes through a trusted proxy (`FORWARDED_ALLOW_IPS`).
- Each column gets a third of `DEMO_DAILY_BUDGET_USD`, so the cap can be overshot by at most one call per column per running extraction. That is 6 calls at worst, cents on Haiku with fixed `max_tokens`.
- The review queue needs `DEMO_REVIEW_TOKEN`; without it, nothing is held. Saved labels are tagged `source: demo-review`, so they never mix into the frozen eval sets.
- Tesseract writes a temporary file, so run the container with `/tmp` on tmpfs. The model-answer caches are deleted at startup and every UTC day.
Would change if: the demo ran several replicas. Spend and rate limits would then need shared storage.

## 2026-12-14: PaddleOCR-VL-1.6 called with the `OCR:` prompt on the whole receipt
Context: The model card documents element-level prompts. Full-page parsing is the PaddleOCR `doc_parser` pipeline (a layout model, then the VL model).
Chose: one call with the `OCR:` prompt on the whole receipt, which is single-column. This is untested against a live server.
Would change if: text comes back out of order or truncated on real receipts. Then switch to `doc_parser` with the vLLM backend.

## 2026-12-14: The project lives in the `mathtut` repo
Context: This repo was created for project 3 (the math tutor), and this is project 2.
Chose: build here, at the author's request.
Would change if: project 3 starts. Then move this project to its own repo, so each portfolio link has one project.
