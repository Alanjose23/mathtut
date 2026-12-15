import json
from decimal import Decimal

import pytest

from receipt_extract.metrics import (
    RULES,
    cord_gold,
    line_item_f1,
    parse_amount,
    score_document,
    validation_problems,
)
from receipt_extract.schema import LineItem, Receipt


@pytest.mark.parametrize("text, expected", [
    ("43.636", "43636"),  # 3 digits after a separator = thousands (CORD rupiah)
    ("30,000", "30000"),
    ("1,000,000", "1000000"),
    ("RM 9.00", "9.00"),
    ("RM9.00", "9.00"),
    ("$1,234.56", "1234.56"),
    ("1.234,50", "1234.50"),
    ("9.500,00", "9500.00"),
    ("0.50", "0.50"),
    (".50", "0.50"),
    ("0", "0"),
    ("Rp 58000.00", "58000.00"),
    # real CORD gold strings that used to return None
    ("Rp. 35.000", "35000"),
    ("Rp.118.000", "118000"),
    ("Rp. 91,000", "91000"),
    ("Rp.0", "0"),
    # Indonesian "no cents" marks: a trailing dash is not a minus
    ("30.000,-", "30000"),
    ("Rp 30,000.-", "30000"),
    ("30.000-", "30000"),
    # negatives
    ("-1,000", "-1000"),
    ("- 5.000", "-5000"),
    ("(5.000)", "-5000"),
    ("-Rp 34,363", "-34363"),
    ("Rp -5.000", "-5000"),
    # spaces are thousands separators (CORD gold has '18 000')
    ("18 000", "18000"),
    ("1 234,50", "1234.50"),
    ("*46000", "46000"),
    ("@120,000", "120000"),
    (None, None),
    ("", None),
    ("abc", None),
    ("-", None),  # CORD prints '-' for "no tax": no amount, not zero
    ("1.2.3", None),
    ("1234,567", None),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == (None if expected is None else Decimal(expected))


def test_line_item_f1_tolerates_missing_keys():
    gold = [{"description": "Nasi Goreng", "amount": "30.000"}, {"description": "Es Teh"}]
    pred = [{"description": "NASI GORENG", "amount": "30,000"}, {"amount": "5.000"}]
    assert line_item_f1(pred, gold) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert line_item_f1([], []) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert line_item_f1(pred, [])["f1"] == 0.0


def _gt(gt_parse: dict) -> str:
    return json.dumps({"gt_parse": gt_parse})


def test_cord_gold_shapes_from_real_records():
    # single item stored as a dict, priced add-on sub-item (validation 71)
    g = cord_gold(_gt({"menu": {"nm": "Dum Dum Thai Coffee", "cnt": "1", "price": "19.000",
                                "sub": {"nm": "Ice", "cnt": "1", "price": "1.000"}},
                       "sub_total": {"subtotal_price": "20.000"}, "total": {"total_price": "20.000"}}))
    assert g == {"line_items": [{"description": "Dum Dum Thai Coffee", "quantity": "1", "amount": "19.000"},
                                {"description": "Ice", "quantity": "1", "amount": "1.000"}],
                 "subtotal": "20.000", "tax": None, "total": "20.000"}
    # zero-price and nameless subs dropped, name split over two lines, itemsubtotal fallback, list values
    g = cord_gold(_gt({"menu": [
        {"nm": ["-", "Gyro Platter Regular"], "price": "50,000",
         "sub": [{"nm": "Top Oreo", "price": "0"}, {"price": "50,000"}]},
        {"nm": "BLUS WANITA", "unitprice": "@120,000", "cnt": "1", "itemsubtotal": "120,000"},
        {"cnt": "2"},
    ], "sub_total": {"subtotal_price": ["46.636", "46.636"], "tax_price": ["6,818", "0"]}}))
    assert g["line_items"] == [
        {"description": "- Gyro Platter Regular", "quantity": None, "amount": "50,000"},
        {"description": "BLUS WANITA", "quantity": "1", "amount": "120,000"},
        {"description": "", "quantity": "2", "amount": None},
    ]
    assert (g["subtotal"], g["tax"], g["total"]) == ("46.636", "6,818", None)
    Receipt.model_validate(g)  # gold dicts convert straight to Receipt


def _receipt(items=("10.000", "5.000"), subtotal="15.000", tax="1.500", total="16.500", date=None):
    return Receipt(line_items=[LineItem(description=f"item {i}", amount=a) for i, a in enumerate(items)],
                   subtotal=subtotal, tax=tax, total=total, date=date)


def test_validation_problems():
    assert validation_problems(_receipt()) == {}
    assert validation_problems(_receipt(items=("27.500",), subtotal="25.000", tax="2.500",
                                        total="27.500")) == {}  # tax-inclusive item prices
    assert validation_problems(_receipt(items=("7.727", "33.636"), subtotal="41.364", tax="4.136",
                                        total="45.500")) == {}  # 1 rupiah rounding
    bad = _receipt(items=("10.000", "6.000"), total=None, date="31/02/2018")
    assert validation_problems(bad) == {
        "missing_total": "missing total",
        "items_vs_subtotal": "line items add up to 16000, but subtotal says 15000",
        "unreadable_date": "date is unreadable",
    }
    assert set(validation_problems(_receipt(total="20.000"))) == {"subtotal_tax_total"}
    assert set(validation_problems(bad, rules=("missing_total",))) == {"missing_total"}
    assert set(validation_problems(Receipt())) == {"missing_total"} and "missing_total" in RULES


CORD_FIELDS = ("line_items", "subtotal", "tax", "total")
SROIE_FIELDS = ("merchant_name", "merchant_address", "date", "total")


def test_score_document_cord():
    gold = {"line_items": [{"description": "item 0", "amount": "10,000"}, {"description": "item 1",
                                                                          "amount": "5,000"}],
            "subtotal": "15,000", "tax": "1,500", "total": "16,500"}
    scores = score_document(_receipt(), gold, CORD_FIELDS)
    assert scores == {"line_items_f1": 1.0, "line_items_precision": 1.0, "line_items_recall": 1.0,
                      "subtotal": 1.0, "tax": 1.0, "total": 1.0, "all_correct": 1.0}
    scores = score_document(_receipt(items=("10.000",)), gold, CORD_FIELDS)
    assert scores["line_items_precision"] == 1.0 and scores["line_items_recall"] == 0.5
    assert scores["total"] == 1.0 and scores["all_correct"] == 0.0
    failed = score_document(None, gold, CORD_FIELDS)
    assert failed.keys() == scores.keys() and set(failed.values()) == {0.0}


def test_score_document_sroie():
    gold = {"merchant_name": "SYARIKAT PERNIAGAAN GIN KEE", "merchant_address": "NO 290, JALAN AIR PANAS",
            "date": "04/12/2017", "total": "7.00"}
    pred = Receipt(merchant_name="Syarikat Perniagaan Gin Kee.", merchant_address="NO 290 JALAN AIR PANA",
                   date="4 Dec 2017", total="RM 7.00")
    scores = score_document(pred, gold, SROIE_FIELDS)
    assert scores["merchant_name"] == 1.0 and scores["merchant_name_soft"] == 1.0
    assert scores["merchant_address"] == 0.0 and 0.9 < scores["merchant_address_soft"] < 1.0
    assert scores["date"] == 1.0 and scores["total"] == 1.0
    assert scores["all_correct"] == 0.0  # soft text scores don't count
    assert score_document(pred, gold, SROIE_FIELDS, dayfirst=False)["date"] == 0.0
    with pytest.raises(ValueError):
        score_document(pred, gold, ("total", "colour"))
