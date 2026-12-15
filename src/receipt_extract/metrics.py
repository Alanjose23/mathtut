import json
import re
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

import numpy as np
from dateutil import parser as dateparser
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from receipt_extract.schema import Receipt


def parse_amount(text) -> Decimal | None:
    """'43.636' -> 43636, '30,000' -> 30000, 'RM 9.00' -> 9.00, '1.234,50' -> 1234.50,
    'Rp. 30.000' / '30.000,-' / '18 000' -> 30000 / 30000 / 18000, '-1,000' / '(1.000)' -> -1000.
    A dot or comma followed by exactly three digits is read as a thousands separator,
    which is right for CORD (Indonesian rupiah) but wrong for 3-decimal currencies."""
    if text is None:
        return None
    # Drop a currency abbreviation's dot ('Rp.'), then everything but digits, separators, '-' and
    # parentheses. Spaces vanish, so '18 000' reads as 18000.
    s = re.sub(r"[^\d.,()\-]", "", re.sub(r"(?<=[^\W\d_])[.,]", "", str(text)))
    negative = s.startswith(("-", "("))
    s = s.lstrip("-(").rstrip(".,-)")  # a trailing '-', ',-' or '.-' means "no cents", not negative
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        value = Decimal(re.sub(r"[.,]", "", s))
    elif m := re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})*|\d*)[.,](\d{1,2})", s):
        value = Decimal(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    elif re.fullmatch(r"\d+", s):
        value = Decimal(s)
    else:
        return None
    return -value if negative else value


def normalize_text(text) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text or "").upper())).strip()


def text_score(pred, gold) -> float:
    """ANLS-style: 1 minus normalized edit distance, counted as 0 below 0.5."""
    p, g = normalize_text(pred), normalize_text(gold)
    if not p and not g:
        return 1.0
    similarity = Levenshtein.normalized_similarity(p, g)
    return similarity if similarity >= 0.5 else 0.0


def normalize_date(text, dayfirst: bool = True) -> str | None:
    s = str(text)
    try:
        # A year-first date is ISO order (dayfirst would read '2019-01-02' as 1 Feb). A fixed default
        # keeps partial dates ('Jan-2019') from being filled in from today's date.
        return dateparser.parse(s, dayfirst=dayfirst and not re.match(r"\s*\d{4}", s),
                                default=datetime(1900, 1, 1)).date().isoformat()
    except (ValueError, OverflowError):
        return None


def line_item_f1(pred_items: list[dict], gold_items: list[dict], min_name_similarity: float = 0.8) -> dict:
    """Pair predicted and gold line items one-to-one (Hungarian algorithm), then count
    a pair as correct only if the names are similar AND the amounts match exactly."""
    if not pred_items or not gold_items:
        score = float(not pred_items and not gold_items)
        return {"precision": score, "recall": score, "f1": score}
    sim = np.array([[Levenshtein.normalized_similarity(normalize_text(p.get("description")),
                                                       normalize_text(g.get("description")))
                     for g in gold_items] for p in pred_items])
    gold_amounts = [parse_amount(g.get("amount")) for g in gold_items]
    same_amount = np.array([[parse_amount(p.get("amount")) == a for a in gold_amounts] for p in pred_items])
    match = (sim >= min_name_similarity) & same_amount
    # Most correct pairs first, then name similarity: pairing by name alone ties on repeated names
    # ('Kopi Susu' at 19.000 and 38.000) and could pair them crosswise, making the score depend on order.
    # A match must outweigh any similarity total, which is at most min(sim.shape) <= sim.size.
    rows, cols = linear_sum_assignment(-(sim.size * match + sim))
    correct = int(match[rows, cols].sum())
    precision, recall = correct / len(pred_items), correct / len(gold_items)
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _first(value):
    return value[0] if isinstance(value, list) and value else value


def _cord_item(m: dict) -> dict:
    nm = m.get("nm", "")
    # a name split over two printed lines comes as a list; 'itemsubtotal' is the line total when no 'price'
    return {"description": " ".join(nm) if isinstance(nm, list) else nm, "quantity": _first(m.get("cnt")),
            "amount": _first(m.get("price", m.get("itemsubtotal")))}


def cord_gold(ground_truth: str) -> dict:
    """Map one CORD v2 'ground_truth' string onto this project's field names.
    A nested 'sub' item becomes its own line item only if it has a name and a non-zero price: those are
    charged add-ons ('PEARL (R) 4,000') that the subtotal includes; zero-price subs are options."""
    gt = json.loads(ground_truth)["gt_parse"]
    menu = gt.get("menu", [])
    if isinstance(menu, dict):  # single-item receipts store a dict instead of a list
        menu = [menu]
    items = []
    for m in menu:
        subs = m.get("sub", [])
        items.append(_cord_item(m))
        items += [_cord_item(s) for s in ([subs] if isinstance(subs, dict) else subs)
                  if s.get("nm") and parse_amount(_first(s.get("price")))]
    sub_total = _first(gt.get("sub_total")) or {}
    total = _first(gt.get("total")) or {}
    return {
        "line_items": items,
        "subtotal": _first(sub_total.get("subtotal_price")),
        "tax": _first(sub_total.get("tax_price")),
        "total": _first(total.get("total_price")),
    }


RULES: tuple[str, ...] = ("missing_total", "items_vs_subtotal", "unreadable_date")


def _close(a: Decimal, b: Decimal) -> bool:
    """Equal up to rounding: per-line tax rounding leaves a unit or so, well under 0.1%."""
    return abs(a - b) <= max(Decimal("0.01"), abs(b) / 1000)


def validation_problems(r: Receipt, rules=RULES) -> dict[str, str]:
    """Arithmetic checks: rule name -> message, failed rules only. Run them on the gold labels first:
    discounts, service charges and rounding make real receipts fail rules that look obviously true."""
    total, subtotal = parse_amount(r.total), parse_amount(r.subtotal)
    items = [parse_amount(i.amount) for i in r.line_items]
    problems = {}
    if total is None:
        problems["missing_total"] = "missing total"
    # with tax-inclusive prices the items add up to the total, not to the net subtotal
    if (items and None not in items and subtotal is not None and not _close(sum(items), subtotal)
            and not (total is not None and _close(sum(items), total))):
        problems["items_vs_subtotal"] = f"line items add up to {sum(items)}, but subtotal says {subtotal}"
    if r.date is not None and normalize_date(r.date) is None:
        problems["unreadable_date"] = "date is unreadable"
    return {rule: msg for rule, msg in problems.items() if rule in rules}


AMOUNT_FIELDS = ("subtotal", "tax", "total")
TEXT_FIELDS = ("merchant_name", "merchant_address")


def score_document(pred: Receipt | None, gold: dict, fields: Sequence[str],
                   dayfirst: bool = True) -> dict[str, float]:
    """Per-field scores for one document. A failed extraction (pred None) scores 0.0 on every key."""
    r = Receipt() if pred is None else pred
    scores = {}
    for f in fields:
        p, g = getattr(r, f, None), gold.get(f)
        if f in AMOUNT_FIELDS:
            scores[f] = float(parse_amount(p) == parse_amount(g))
        elif f in TEXT_FIELDS:
            scores[f] = float(normalize_text(p) == normalize_text(g))
            scores[f + "_soft"] = text_score(p, g)
        elif f == "date":
            # an unreadable date falls back to its raw text, so 'N/A' never equals a missing (None) date
            scores[f] = float((normalize_date(p, dayfirst) or p) == (normalize_date(g, dayfirst) or g))
        elif f == "line_items":
            f1 = line_item_f1([i.model_dump() for i in p], g or [])
            scores |= {"line_items_f1": f1["f1"], "line_items_precision": f1["precision"],
                       "line_items_recall": f1["recall"]}
        else:
            raise ValueError(f"unknown field {f!r}")
    exact = [v for k, v in scores.items() if not k.endswith(("_soft", "_precision", "_recall"))]
    scores["all_correct"] = float(all(v == 1.0 for v in exact))
    return dict.fromkeys(scores, 0.0) if pred is None else scores
