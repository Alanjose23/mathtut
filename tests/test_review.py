from receipt_extract.metrics import RULES
from receipt_extract.review import MAX_GOLD_FAIL_RATE, calibrate_rules, kept_rules, review_curve, risk_score
from receipt_extract.schema import LineItem, Receipt


def _r(total="16.500", subtotal="15.000", tax="1.500"):
    return Receipt(line_items=[LineItem(description="a", amount="15.000")], subtotal=subtotal, tax=tax,
                   total=total)


def test_calibrate_and_keep_rules():
    rates = calibrate_rules([_r(), _r(total=None), _r(total="17.000"), _r()])
    assert rates == {"missing_total": 0.25, "items_vs_subtotal": 0.0, "subtotal_tax_total": 0.25,
                     "unreadable_date": 0.0}
    assert MAX_GOLD_FAIL_RATE == 0.05
    assert kept_rules({"a": 0.0, "b": 0.05, "c": 0.06}) == ("a", "b")


def test_risk_score():
    assert risk_score(_r(), [_r(), _r(total="16,500")], RULES) == 0
    assert risk_score(_r(), [_r(total="16.600"), None], RULES) == 2  # a failed other counts as disagreeing
    assert risk_score(_r(total="17.000"), [], RULES) == 1  # subtotal + tax != total
    assert risk_score(_r(total="17.000"), [], ("missing_total",)) == 0
    assert risk_score(None, [_r(), _r()], RULES) == len(RULES) + 2 + 1


def test_review_curve():
    points = review_curve([0, 0, 1, 2], [True, True, True, False])
    assert points == [
        {"threshold": 2, "review_rate": 0.0, "n_auto": 4, "auto_accuracy": 0.75},
        {"threshold": 1, "review_rate": 0.25, "n_auto": 3, "auto_accuracy": 1.0},
        {"threshold": 0, "review_rate": 0.5, "n_auto": 2, "auto_accuracy": 1.0},
    ]
    assert review_curve([], []) == []
