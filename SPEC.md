# SPEC: Receipt extraction comparison

## What it does

Runs the same receipt images through three extraction pipelines and measures which one reads receipts best, at what cost and speed:

| Pipeline | Reads the image with | Maps text to fields with |
|---|---|---|
| A | PaddleOCR-VL-1.6 (0.9B document parser, self-hosted on a GPU) | the shared mapper prompt and an LLM |
| B | a vision-language model, image straight to JSON | (same call) |
| C | Tesseract (classic CPU OCR), the baseline | the shared mapper prompt and an LLM |

Each pipeline runs on three model tiers: Claude Opus 5.5 (frontier), Claude Haiku 5.5 (cheaper hosted), and a small open model served through an OpenAI-compatible endpoint (vLLM or Ollama).

It then adds arithmetic checks and agreement between pipelines, routes risky documents to a human review queue, and plots accuracy on auto-accepted documents against the share sent to review.

## Inputs

- **Datasets:** CORD v2 validation (dev, 100), CORD v2 test (100), SROIE test (100), and 30 to 50 of the author's own receipts.
- **Demo:** one receipt image upload (JPEG or PNG, at most 5 MB).

## Outputs

- `evals/results/raw/<split>__<pipeline>-<model>.jsonl`: one extracted `Receipt` per document, with cost, latency and error.
- `evals/results/<split>__<pipeline>-<model>.csv`: per-document scores.
- `evals/results/summary.md`: per-field accuracy, line-item F1, share of documents with every field right, cost per 1,000 pages, p50/p95 latency.
- `evals/results/review_curve_*.csv` and `.png`: accuracy on auto-accepted documents against review rate.
- A web demo: three columns (A, B, C) with extracted fields, failed checks, cost and time; a review queue whose corrections are saved as new labels.

## Target schema

`Receipt`: merchant_name, merchant_address, date, line_items (description, quantity, amount), subtotal, tax, total. Every value is text exactly as printed; code normalizes amounts and dates once, the same way for every pipeline.

## Scoring

Only the fields a dataset labels are scored: CORD scores line items, subtotal, tax and total; SROIE scores company, address, date and total; the own set scores every field labeled.

## Non-goals

- Multi-page documents, handwriting, and languages other than those in CORD and SROIE (stretch goals only).
- Fine-tuning or distillation (stretch goals only).
- Storing uploaded images. The demo processes uploads in memory and keeps no image after review.
- Production authentication. The demo is public and protected by rate limits and a daily spending cap.
