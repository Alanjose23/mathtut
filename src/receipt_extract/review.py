"""Route risky extractions to human review: rules calibrated on gold, plus pipeline disagreement."""
from collections.abc import Sequence

from receipt_extract.metrics import RULES, parse_amount, validation_problems
from receipt_extract.schema import Receipt

MAX_GOLD_FAIL_RATE = 0.05  # a rule that fails on more gold receipts than this flags too many correct ones


def calibrate_rules(gold: list[Receipt]) -> dict[str, float]:
    """Share of gold receipts failing each rule."""
    failed = [validation_problems(r) for r in gold]
    return {rule: sum(rule in f for f in failed) / len(gold) for rule in RULES}


def kept_rules(rates: dict[str, float]) -> tuple[str, ...]:
    return tuple(rule for rule, rate in rates.items() if rate <= MAX_GOLD_FAIL_RATE)


def risk_score(pred: Receipt | None, others: list[Receipt | None], rules) -> int:
    """Failed rules + other pipelines whose total disagrees. A failed other counts as disagreeing."""
    if pred is None:
        return len(rules) + len(others) + 1
    total = parse_amount(pred.total)
    disagree = sum(parse_amount(o.total if o is not None else None) != total for o in others)
    return len(validation_problems(pred, rules)) + disagree


def review_curve(risks: Sequence[float], correct: Sequence[bool]) -> list[dict]:
    """For each threshold t, documents with risk > t go to review; t = max risk reviews nothing."""
    points = []
    for t in sorted(set(risks), reverse=True):
        auto = [ok for risk, ok in zip(risks, correct, strict=True) if risk <= t]
        points.append({"threshold": t, "review_rate": 1 - len(auto) / len(risks), "n_auto": len(auto),
                       "auto_accuracy": sum(auto) / len(auto) if auto else None})
    return points
