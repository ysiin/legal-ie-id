"""Loader dataset IndoLER (Nuranti & Yulianti, 2020).

993 dokumen putusan Mahkamah Agung yang sudah ditokenisasi dan dianotasi
dengan 20 jenis entitas dalam format IOB. Split train/val/test mengikuti
file *.ids.csv resmi dari repositori aslinya.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Label jenis dakwaan yang dipakai untuk klasifikasi (Teknik AI ke-2).
# Kelas lain (komul, kombinasi, dst.) hanya berjumlah <15 dokumen sehingga
# tidak layak dilatih dan dibuang.
DAKWAAN_CLASSES = ("tunggal", "alternatif", "subsider")


def load_documents(path: Path | None = None) -> list[dict]:
    path = path or DATA_DIR / "indoler.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_ids(name: str) -> set[int]:
    with open(DATA_DIR / f"{name}.ids.csv", encoding="utf-8") as f:
        return {int(line.strip()) for line in f if line.strip()}


def load_splits(docs: list[dict] | None = None) -> dict[str, list[dict]]:
    """Kembalikan dict {train, val, test} sesuai split resmi IndoLER."""
    docs = docs or load_documents()
    splits = {name: _load_ids(name) for name in ("train", "val", "test")}
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for doc in docs:
        for name, ids in splits.items():
            if doc["id"] in ids:
                out[name].append(doc)
                break
    return out
