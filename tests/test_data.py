import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from receipt_extract import data


def _jpeg(color="white", size=(8, 12)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def fake_hf(tmp_path, monkeypatch):
    """Tiny parquet files shaped like the CORD and SROIE ones, and an empty manifest folder."""
    cord_gt = json.dumps({"gt_parse": {"menu": {"nm": "TEA", "cnt": "1", "price": "5.000"},
                                       "total": {"total_price": "5.000"}}})
    pq.write_table(pa.table({"image": [{"bytes": _jpeg(), "path": None}] * 2, "ground_truth": [cord_gt] * 2}),
                   tmp_path / "cord.parquet")
    keys = ["X3", "X51005705759", "X1", "X2"]  # X51005705759 is a mirror-added label
    entities = [{"company": k, "address": "A", "date": "01/02/2019", "total": "9.00"} for k in keys]
    images = [{"bytes": _jpeg(size=(10 + i, 10)), "path": None} for i in range(len(keys))]
    pq.write_table(pa.table({"image": images, "key": keys, "entities": entities}), tmp_path / "sroie.parquet")
    monkeypatch.setattr(data, "_parquet", lambda name: str(tmp_path / f"{name.split('-')[0]}.parquet"))
    monkeypatch.setattr(data, "DATASETS", tmp_path)
    return tmp_path


def test_manifest_built_once_then_read_back(fake_hf, monkeypatch):
    gold = data.load_gold("cord-dev")
    assert [i for i, _ in gold] == ["cord-dev-000", "cord-dev-001"]
    assert gold[0][1] == {"line_items": [{"description": "TEA", "quantity": "1", "amount": "5.000"}],
                          "subtotal": None, "tax": None, "total": "5.000"}
    monkeypatch.setattr(data, "build_manifest", lambda name: pytest.fail("manifest should be read back"))
    assert data.load_gold("cord-dev") == gold
    [doc] = data.load_split("cord-dev", limit=1)
    assert (doc.id, doc.image.size, doc.fields) == ("cord-dev-000", (8, 12), data.FIELDS["cord"])


def test_sroie_picks_sorted_ids_without_mirror_labels_and_finds_images(fake_hf):
    gold = data.load_gold("sroie-test")
    assert [i for i, _ in gold] == ["X1", "X2", "X3"]
    assert gold[0][1] == {"merchant_name": "X1", "merchant_address": "A", "date": "01/02/2019",
                          "total": "9.00"}
    docs = list(data.load_split("sroie-test", limit=2))
    assert [d.image.size for d in docs] == [(12, 10), (13, 10)]  # X1 is parquet row 2, X2 row 3
    assert docs[0].fields == data.FIELDS["sroie"] and docs[0].dayfirst


def test_committed_cord_manifests():
    for split in ("cord-dev", "cord-test"):
        gold = data.load_gold(split)
        assert len(gold) == len({i for i, _ in gold}) == 100
        assert all(set(g) == {"line_items", "subtotal", "tax", "total"} for _, g in gold)


def test_own_split(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "OWN", tmp_path)
    assert list(data.load_split("own")) == [] and data.load_gold("own") == []
    (tmp_path / "images").mkdir()
    Image.new("RGB", (20, 30)).save(tmp_path / "images" / "own-001.jpg")
    (tmp_path / "labels.jsonl").write_text(
        json.dumps({"id": "own-001", "gold": {"total": "$1.29", "date": "03/14/2026"}}) + "\n\n")
    [doc] = data.load_split("own")
    assert (doc.id, doc.fields, doc.image.size) == ("own-001", ("date", "total"), (20, 30))
    assert doc.dayfirst is False
    (tmp_path / "labels.jsonl").write_text(json.dumps({"id": "own-002", "gold": {"totl": "1"}}))
    with pytest.raises(ValueError, match="totl"):
        data.load_gold("own")


def test_unknown_split_raises():
    with pytest.raises(ValueError):
        data.load_split("cord-train")
    with pytest.raises(ValueError):
        data.load_gold("sroie")
