"""Pipeline inferensi end-to-end: orkestrasi CRF (NER) -> SVM (klasifikasi).

Alur:  teks mentah
       -> preprocessing (case folding, tokenisasi, chunking)
       -> [Teknik 1] CRF mengekstrak 20 jenis entitas legal
       -> [Teknik 2] SVM memprediksi jenis dakwaan; salah satu fiturnya
          adalah jumlah pasal dakwaan hasil ekstraksi CRF
       -> JSON terstruktur
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features import sequence_to_features
from src.preprocessing import chunk_sequence, tokenize
from src.train_classifier import MAX_TOKENS, count_dakwaan_spans

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MIN_TOKENS = 10
MAX_INPUT_TOKENS = 150_000


class PipelineError(ValueError):
    """Kesalahan input yang bisa dijelaskan ke pengguna (HTTP 400)."""


@lru_cache(maxsize=1)
def load_models():
    ner = joblib.load(MODELS_DIR / "ner_crf.joblib")
    clf_path = MODELS_DIR / "clf_dakwaan.joblib"
    clf = joblib.load(clf_path) if clf_path.exists() else None
    return ner, clf


def tags_to_spans(tokens: list[str], tags: list[str]) -> list[dict]:
    """Gabungkan label IOB menjadi span entitas utuh."""
    spans, current = [], None
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag.startswith("B-"):
            if current:
                spans.append(current)
            current = {"label": tag[2:], "start": i, "end": i + 1}
        elif tag.startswith("I-") and current and tag[2:] == current["label"]:
            current["end"] = i + 1
        else:
            if current:
                spans.append(current)
            current = None
    if current:
        spans.append(current)
    for s in spans:
        s["text"] = " ".join(tokens[s["start"]:s["end"]])
    return spans


def extract(text: str) -> dict:
    """Jalankan seluruh pipeline pada teks dokumen mentah."""
    if not isinstance(text, str) or not text.strip():
        raise PipelineError("Teks dokumen kosong. Kirim field 'text' berisi "
                            "isi dokumen putusan.")
    tokens = tokenize(text)
    if len(tokens) < MIN_TOKENS:
        raise PipelineError(f"Dokumen terlalu pendek ({len(tokens)} token). "
                            f"Minimal {MIN_TOKENS} token.")
    if len(tokens) > MAX_INPUT_TOKENS:
        raise PipelineError(f"Dokumen terlalu panjang ({len(tokens):,} token). "
                            f"Maksimal {MAX_INPUT_TOKENS:,} token.")

    ner, clf = load_models()

    # --- Teknik 1: NER dengan CRF -----------------------------------------
    tags: list[str] = []
    for chunk, _ in chunk_sequence(tokens):
        tags.extend(ner.predict_single(sequence_to_features(chunk)))
    spans = tags_to_spans(tokens, tags)

    entities: dict[str, list[str]] = {}
    for s in spans:
        entities.setdefault(s["label"], [])
        if s["text"] not in entities[s["label"]]:
            entities[s["label"]].append(s["text"])

    result = {
        "num_tokens": len(tokens),
        "entities": entities,
        "spans": spans,
        "tokens": tokens,
    }

    # --- Teknik 2: klasifikasi jenis dakwaan (fitur dari output CRF) ------
    if clf is not None:
        head = tokens[:MAX_TOKENS]
        x = pd.DataFrame([{
            "text": " ".join(head),
            "n_pasal_dakwaan": count_dakwaan_spans(tags[:MAX_TOKENS]),
        }])
        proba = clf.predict_proba(x)[0]
        classes = list(clf.classes_)
        best = int(proba.argmax())
        result["jenis_dakwaan"] = {
            "label": classes[best],
            "confidence": round(float(proba[best]), 4),
            "n_pasal_dakwaan_terdeteksi": int(x["n_pasal_dakwaan"][0]),
        }

    return result
