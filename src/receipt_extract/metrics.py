import json
import re
from decimal import Decimal

import numpy as np
from dateutil import parser as dateparser
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from receipt_extract.schema import Receipt


def parse_amount(text) -> Decimal | None:
    """'43.636' -> 43636, '30,000' -> 30000, 'RM 9.00' -> 9.00, '1.234,50' -> 1234.50.
    A dot or comma followed by exactly three digits is read as a thousands separator,
    which is right for CORD (Indonesian rupiah) but wrong for 3-decimal currencies."""
    if text is None:
        return None
    s = re.sub(r"[^\d.,\-]", "", str(text))
    negative = s.startswith("-")
    s = s.lstrip("-")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        value = Decimal(re.sub(r"[.,]", "", s))
    elif m := re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})*|\d+)[.,](\d{1,2})", s):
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
    try:
        return dateparser.parse(str(text), dayfirst=dayfirst).date().isoformat()
    except (ValueError, OverflowError):
        return None


def line_item_f1(pred_items: list[dict], gold_items: list[dict], min_name_similarity: float = 0.8) -> dict:
    """Pair predicted and gold line items one-to-one (Hungarian algorithm), then count
    a pair as correct only if the names are similar AND the amounts match exactly."""
    if not pred_items or not gold_items:
        score = float(not pred_items and not gold_items)
        return {"precision": score, "recall": score, "f1": score}
    sim = np.array([[Levenshtein.normalized_similarity(normalize_text(p["description"]),
                                                       normalize_text(g["description"]))
                     for g in gold_items] for p in pred_items])
    rows, cols = linear_sum_assignment(-sim)  # maximize total name similarity
    correct = sum(1 for r, c in zip(rows, cols, strict=True)
                  if sim[r, c] >= min_name_similarity
                  and parse_amount(pred_items[r]["amount"]) == parse_amount(gold_items[c]["amount"]))
    precision, recall = correct / len(pred_items), correct / len(gold_items)
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _first(value):
    return value[0] if isinstance(value, list) and value else value


def cord_gold(ground_truth: str) -> dict:
    """Map one CORD v2 'ground_truth' string onto this project's field names."""
    gt = json.loads(ground_truth)["gt_parse"]
    menu = gt.get("menu", [])
    if isinstance(menu, dict):  # single-item receipts store a dict instead of a list
        menu = [menu]
    sub_total = _first(gt.get("sub_total")) or {}
    total = _first(gt.get("total")) or {}
    return {
        "line_items": [{"description": _first(m.get("nm", "")), "quantity": _first(m.get("cnt")),
                        "amount": _first(m.get("price"))} for m in menu],
        "subtotal": _first(sub_total.get("subtotal_price")),
        "tax": _first(sub_total.get("tax_price")),
        "total": _first(total.get("total_price")),
    }


def validation_problems(r: Receipt, tolerance: Decimal = Decimal("0.01")) -> list[str]:
    """Arithmetic checks. Run them on the gold labels first: discounts, service charges
    and rounding make real receipts fail rules that look obviously true."""
    problems = []
    total, subtotal, tax = parse_amount(r.total), parse_amount(r.subtotal), parse_amount(r.tax)
    items = [parse_amount(i.amount) for i in r.line_items]
    if total is None:
        problems.append("missing total")
    if items and None not in items and subtotal is not None and abs(sum(items) - subtotal) > tolerance:
        problems.append(f"line items add up to {sum(items)}, but subtotal says {subtotal}")
    if subtotal is not None and total is not None and abs(subtotal + (tax or 0) - total) > tolerance:
        problems.append(f"subtotal + tax = {subtotal + (tax or 0)}, but total says {total}")
    if r.date is not None and normalize_date(r.date) is None:
        problems.append("date is unreadable")
    return problems
