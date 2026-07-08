"""Training model NER: Conditional Random Fields (CRF).

CRF dipilih karena NER adalah masalah *sequence labeling*: label sebuah
token bergantung pada label token di sekitarnya (setelah "hakim ketua"
hampir pasti muncul nama orang). Berbeda dengan Naive Bayes/SVM per-token
yang memutuskan tiap kata secara independen, CRF memodelkan probabilitas
seluruh urutan label sekaligus.

Jalankan:  python -m src.train_ner [--max-train-docs N] [--max-iter N]
Output  :  models/ner_crf.joblib, reports/metrics_ner.json,
           reports/ner_classification_report.txt, reports/ner_errors.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import sklearn_crfsuite
from seqeval.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset import load_splits
from src.features import sequence_to_features
from src.preprocessing import chunk_sequence

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def docs_to_chunks(
    docs: list[dict], keep_o_frac: float = 1.0
) -> list[tuple[list[str], list[str]]]:
    """Pecah dokumen menjadi chunk. `keep_o_frac` mengontrol downsampling:
    57% chunk putusan tidak mengandung entitas sama sekali (bagian narasi
    panjang), sehingga hanya sebagian kecil yang perlu dipertahankan sebagai
    contoh negatif. Ini memangkas waktu training >50% tanpa membuang
    satu pun contoh entitas. Sampling deterministik (seed tetap)."""
    rng = random.Random(42)
    chunks = []
    for doc in docs:
        for tokens, tags in chunk_sequence(doc["text"], doc["text-tags"]):
            if (
                keep_o_frac < 1.0
                and all(t == "O" for t in tags)
                and rng.random() > keep_o_frac
            ):
                continue
            chunks.append((tokens, tags))
    return chunks


def feature_generator(chunks):
    """Generator agar fitur tidak menumpuk di memori Python; crfsuite
    menyalinnya ke struktur C++ yang jauh lebih hemat."""
    for tokens, _ in chunks:
        yield sequence_to_features(tokens)


def collect_errors(chunks, y_true, y_pred, limit=30):
    """Kumpulkan contoh kesalahan prediksi untuk analisis error di artikel."""
    errors = []
    for (tokens, _), yt, yp in zip(chunks, y_true, y_pred):
        for i, (t, p) in enumerate(zip(yt, yp)):
            if t != p:
                lo, hi = max(0, i - 4), min(len(tokens), i + 5)
                errors.append({
                    "context": " ".join(tokens[lo:hi]),
                    "token": tokens[i],
                    "gold": t,
                    "pred": p,
                })
                if len(errors) >= limit:
                    return errors
                break  # satu contoh per chunk agar bervariasi
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-docs", type=int, default=None)
    parser.add_argument("--max-iter", type=int, default=45)
    parser.add_argument("--algo", default="l2sgd", help="l2sgd atau lbfgs")
    parser.add_argument("--keep-o-frac", type=float, default=0.10,
                        help="fraksi chunk tanpa entitas yang dipertahankan")
    parser.add_argument("--test-limit", type=int, default=None,
                        help="batasi jumlah dokumen test (untuk uji cepat)")
    args = parser.parse_args()

    print("Memuat dataset IndoLER ...")
    splits = load_splits()
    train_docs = splits["train"][: args.max_train_docs]
    test_docs = splits["test"][: args.test_limit]
    print(f"train: {len(train_docs)} dokumen | test: {len(test_docs)} dokumen")

    train_chunks = docs_to_chunks(train_docs, keep_o_frac=args.keep_o_frac)
    test_chunks = docs_to_chunks(test_docs)  # test TANPA downsampling
    y_train = [tags for _, tags in train_chunks]
    print(f"train: {len(train_chunks)} sekuens, "
          f"{sum(len(t) for t, _ in train_chunks):,} token")

    # l2sgd: SGD dengan regularisasi L2 — konvergen jauh lebih cepat secara
    # wall-clock dibanding L-BFGS pada korpus jutaan token. L-BFGS tetap
    # tersedia via --algo lbfgs untuk pembanding.
    params = {"max_iterations": args.max_iter}
    if args.algo == "lbfgs":
        params.update({"c1": 0.1, "c2": 0.05})
    elif args.algo == "l2sgd":
        params.update({"c2": 0.1})
    crf = sklearn_crfsuite.CRF(
        algorithm=args.algo,
        all_possible_transitions=True,
        **params,
    )

    t0 = time.time()
    crf.fit(feature_generator(train_chunks), y_train)
    train_time = time.time() - t0
    print(f"Training selesai dalam {train_time:.1f}s")

    print("Evaluasi pada test set ...")
    x_test = [sequence_to_features(tokens) for tokens, _ in test_chunks]
    y_test = [tags for _, tags in test_chunks]
    t0 = time.time()
    y_pred = crf.predict(x_test)
    predict_time = time.time() - t0

    metrics = {
        "model": f"CRF ({args.algo}, max_iter={args.max_iter})",
        "train_docs": len(train_docs),
        "test_docs": len(test_docs),
        "train_seconds": round(train_time, 1),
        "predict_seconds": round(predict_time, 1),
        "token_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
    }
    report = classification_report(y_test, y_pred, digits=3)
    print(report)
    print(metrics)

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(crf, MODELS_DIR / "ner_crf.joblib")
    with open(REPORTS_DIR / "metrics_ner.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(REPORTS_DIR / "ner_classification_report.txt", "w") as f:
        f.write(report)
    with open(REPORTS_DIR / "ner_errors.json", "w") as f:
        json.dump(collect_errors(test_chunks, y_test, y_pred), f,
                  indent=2, ensure_ascii=False)
    print(f"Model tersimpan di {MODELS_DIR / 'ner_crf.joblib'}")


if __name__ == "__main__":
    main()
