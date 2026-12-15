"""Evaluation splits: frozen gold manifests in evals/datasets/, images read from the Hugging Face cache."""

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from receipt_extract.metrics import cord_gold
from receipt_extract.schema import Receipt

DATASETS = Path(__file__).resolve().parents[2] / "evals" / "datasets"
OWN = DATASETS / "own"

FIELDS = {
    "cord": ("line_items", "subtotal", "tax", "total"),
    "sroie": ("merchant_name", "merchant_address", "date", "total"),
    "own": tuple(Receipt.model_fields),
}
SPLITS = ("cord-dev", "cord-test", "sroie-test", "own")

# Pinned revisions keep manifest row numbers pointing at the same images forever.
_CORD = ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98")
_SROIE = ("jsdnrs/ICDAR2019-SROIE", "bffe40c26759f3376ec2b3ae9031dbba54cd587c")
PARQUET = {
    "cord-dev": (*_CORD, "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet"),
    "cord-test": (*_CORD, "data/test-00000-of-00001-9c204eb3f4e11791.parquet"),
    "sroie-test": (*_SROIE, "data/test-00000-of-00001.parquet"),
}
# Task 3 labels the mirror's maintainer added (github.com/jsdnrs/ICDAR2019-SROIE, additional_data/test/task3):
# not original competition gold, so never selected.
SROIE_MIRROR_ADDED = frozenset({
    "X51005705759", "X51005715006", "X51005724609", "X51005757220", "X51006401940", "X51006414592",
    "X51006414632", "X51006502535", "X51006556603", "X51006619345", "X51006619782", "X51006714066",
    "X51006913067", "X51009008091",
})
OWN_DAYFIRST = False  # the author's receipts are North American (month-first dates)


@dataclass(frozen=True)
class Doc:
    id: str
    image: Image.Image
    gold: dict
    fields: tuple[str, ...]
    dayfirst: bool


def _parquet(name: str) -> str:
    repo, revision, filename = PARQUET[name]
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def build_manifest(name: str) -> list[dict]:
    """Rows {id, row, gold}; `row` is the image's row in the pinned parquet file."""
    if name.startswith("cord"):
        truths = pq.read_table(_parquet(name), columns=["ground_truth"]).column("ground_truth").to_pylist()
        return [{"id": f"{name}-{i:03d}", "row": i, "gold": cord_gold(gt)} for i, gt in enumerate(truths)]
    rows = pq.read_table(_parquet(name), columns=["key", "entities"]).to_pylist()
    picked = sorted((r["key"], i, r["entities"]) for i, r in enumerate(rows)
                    if r["key"] not in SROIE_MIRROR_ADDED)
    return [{"id": key, "row": i, "gold": {"merchant_name": e["company"], "merchant_address": e["address"],
                                           "date": e["date"], "total": e["total"]}}
            for key, i, e in picked[:100]]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _manifest(name: str) -> list[dict]:
    if name not in PARQUET:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    path = DATASETS / f"{name}.jsonl"
    if not path.exists():  # sroie-test is not committed (see evals/datasets/README.md); built on first use
        rows = build_manifest(name)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return _read_jsonl(path)


def _own_labels() -> list[dict]:
    path = OWN / "labels.jsonl"
    labels = _read_jsonl(path) if path.exists() else []
    for label in labels:  # hand-written: catch typos and numbers-instead-of-text before they skew scores
        if unknown := set(label["gold"]) - set(Receipt.model_fields):
            raise ValueError(f"{path}: {label['id']}: unknown fields {sorted(unknown)}")
        Receipt.model_validate(label["gold"])
    return labels


def load_gold(name: str) -> list[tuple[str, dict]]:
    rows = _own_labels() if name == "own" else _manifest(name)
    return [(r["id"], r["gold"]) for r in rows]


def load_split(name: str, limit: int | None = None) -> Iterator[Doc]:
    """Docs in manifest order; each image is decoded only when its Doc is reached."""
    if name == "own":
        return (Doc(r["id"], ImageOps.exif_transpose(Image.open(OWN / "images" / f"{r['id']}.jpg")),
                    r["gold"], tuple(f for f in FIELDS["own"] if f in r["gold"]), OWN_DAYFIRST)
                for r in _own_labels()[:limit])
    rows = _manifest(name)[:limit]
    # Each parquet file is one or a few row groups, so reading the image column once is as lazy as it gets.
    images = pq.read_table(_parquet(name), columns=["image"]).column("image")
    return (Doc(r["id"], Image.open(io.BytesIO(images[r["row"]]["bytes"].as_py())), r["gold"],
                FIELDS[name.split("-")[0]], True)
            for r in rows)
