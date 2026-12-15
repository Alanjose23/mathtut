# Own receipts (30 to 50)

1. **Photograph** each receipt flat, in good light, whole receipt in frame, one receipt per photo.
   Phone photos are fine; landscape/portrait is fixed automatically from the photo's orientation tag.
2. **Blur** card numbers (all digits, including the last four), your name, and any loyalty or member
   numbers before saving. The blurred photo is the one the pipelines read.
3. **Save** it as `images/<id>.jpg` with ids `own-001`, `own-002`, ... Images are gitignored; they stay on
   your machine unless you choose to commit them.
4. **Label** it: add one line to `labels.jsonl`: `{"id": "<id>", "gold": {...}}`, using the `Receipt` field
   names (`merchant_name`, `merchant_address`, `date`, `line_items`, `subtotal`, `tax`, `total`).
   - Every value is text **exactly as printed**: `"$12.50"`, not `12.5`; dates as printed (read month-first).
     The pipelines follow the same rule; code normalizes both sides the same way.
   - Label every field you can read. `null` means "the receipt does not print this". A field you leave out
     is not scored.
   - Line items: `{"description", "quantity", "amount"}`, amount = the line total as printed.

Example line (a real line must be valid JSON on one line, no comments):

```
{"id": "own-001", "gold": {"merchant_name": "CORNER MARKET", "merchant_address": "12 MAIN ST, SPRINGFIELD", "date": "03/14/2026", "line_items": [{"description": "BANANAS", "quantity": "1", "amount": "1.29"}], "subtotal": "1.29", "tax": null, "total": "$1.29"}}
```

`labels.jsonl` holds merchant names and addresses; think about where you shop before pushing it to a public repo.
