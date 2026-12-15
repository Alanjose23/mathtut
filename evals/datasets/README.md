# Evaluation datasets

Manifests are **frozen: never edited once numbers are reported.** One `{"id", "row", "gold"}` per line; `row` is the
image's row in the pinned Hugging Face parquet file (`receipt_extract.data.PARQUET`). Images are never committed:
they load from the local Hugging Face cache (downloaded on first use).

- `cord-dev.jsonl`: CORD v2 validation, all 100 (dev). `cord-test.jsonl`: CORD v2 test, all 100.
  Source `naver-clova-ix/cord-v2`, CC BY 4.0 (Park et al., 2019, Clova AI).
- `sroie-test.jsonl`: first 100 SROIE test receipts by sorted id, original ICDAR 2019 Task 3 labels only.
  Source `jsdnrs/ICDAR2019-SROIE` (Huang et al., 2019). The mirror says CC BY 4.0, but the license could not be
  confirmed on the competition site, so this file is gitignored and `load_gold("sroie-test")` builds it on first use.
- `own/`: the author's own receipts; see `own/README.md`.
