"""Training model klasifikasi jenis dakwaan: TF-IDF + Linear SVM.

Teknik AI ke-2 dalam orkestrasi. Model memprediksi struktur dakwaan sebuah
putusan (tunggal / alternatif / subsider) dari dua sumber fitur:

1. TF-IDF unigram+bigram — frasa seperti "dakwaan alternatif" atau
   "subsidair" memberi sinyal leksikal langsung.
2. Jumlah entitas "Melanggar UU (Dakwaan)" HASIL EKSTRAKSI MODEL CRF —
   inilah titik orkestrasinya: dakwaan tunggal biasanya hanya menyebut satu
   pasal, sedangkan alternatif/subsider menyebut beberapa pasal. Output
   model NER menjadi input model klasifikasi.

SVM linear dipilih karena bekerja baik pada ruang fitur TF-IDF yang jarang
(sparse) dan berdimensi besar; dibandingkan sebagai baseline dengan
Multinomial Naive Bayes.

Jalankan:  python -m src.train_classifier
Output  :  models/clf_dakwaan.joblib, reports/metrics_classifier.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from src.dataset import DAKWAAN_CLASSES, load_splits

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MAX_TOKENS = 3000  # bagian identitas + dakwaan + tuntutan ada di awal dokumen


def count_dakwaan_spans(tags: list[str]) -> int:
    return sum(1 for t in tags if t == "B-Melanggar UU (Dakwaan)")


def docs_to_frame(docs: list[dict], ner_model=None) -> tuple[pd.DataFrame, list[str]]:
    """Bangun fitur. Jika `ner_model` diberikan, jumlah pasal dihitung dari
    PREDIKSI CRF (kondisi produksi yang sebenarnya); jika tidak, dari label
    gold (dipakai saat training)."""
    rows, labels = [], []
    for doc in docs:
        tokens = doc["text"][:MAX_TOKENS]
        if ner_model is not None:
            from src.features import sequence_to_features
            from src.preprocessing import chunk_sequence

            tags: list[str] = []
            for chunk, _ in chunk_sequence(tokens):
                tags.extend(ner_model.predict_single(sequence_to_features(chunk)))
        else:
            tags = doc["text-tags"][:MAX_TOKENS]
        rows.append({
            "text": " ".join(tokens),
            "n_pasal_dakwaan": count_dakwaan_spans(tags),
        })
        labels.append(doc["indictment"])
    return pd.DataFrame(rows), labels


def build_svm() -> Pipeline:
    features = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                  min_df=2, sublinear_tf=True), "text"),
        ("pasal", MinMaxScaler(), ["n_pasal_dakwaan"]),
    ])
    # CalibratedClassifierCV membungkus LinearSVC agar menghasilkan
    # probabilitas (skor kepercayaan) untuk respons API.
    svm = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced"), cv=3)
    return Pipeline([("features", features), ("clf", svm)])


def build_nb_baseline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                  min_df=2)),
        ("clf", MultinomialNB()),
    ])


def main() -> None:
    print("Memuat dataset ...")
    splits = load_splits()
    train = [d for d in splits["train"] + splits["val"]
             if d["indictment"] in DAKWAAN_CLASSES]
    test = [d for d in splits["test"] if d["indictment"] in DAKWAAN_CLASSES]
    print(f"train: {len(train)} | test: {len(test)} dokumen")

    x_train, y_train = docs_to_frame(train)

    ner_path = MODELS_DIR / "ner_crf.joblib"
    ner_model = joblib.load(ner_path) if ner_path.exists() else None
    mode = "prediksi CRF (end-to-end)" if ner_model else "label gold"
    print(f"Fitur test set memakai: {mode}")
    x_test, y_test = docs_to_frame(test, ner_model=ner_model)

    print("Training LinearSVC (TF-IDF + fitur entitas CRF) ...")
    svm = build_svm()
    svm.fit(x_train, y_train)
    pred_svm = svm.predict(x_test)

    print("Training baseline MultinomialNB (TF-IDF saja) ...")
    nb = build_nb_baseline()
    nb.fit(x_train["text"], y_train)
    pred_nb = nb.predict(x_test["text"])

    report = classification_report(y_test, pred_svm, digits=3)
    print(report)
    metrics = {
        "model": "LinearSVC + TF-IDF(1,2) + n_pasal_dakwaan (fitur dari CRF)",
        "test_feature_mode": mode,
        "train_docs": len(train),
        "test_docs": len(test),
        "svm_accuracy": round(accuracy_score(y_test, pred_svm), 4),
        "svm_macro_f1": round(f1_score(y_test, pred_svm, average="macro"), 4),
        "baseline_nb_accuracy": round(accuracy_score(y_test, pred_nb), 4),
        "baseline_nb_macro_f1": round(f1_score(y_test, pred_nb, average="macro"), 4),
    }
    print(metrics)

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(svm, MODELS_DIR / "clf_dakwaan.joblib")
    with open(REPORTS_DIR / "metrics_classifier.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(REPORTS_DIR / "classifier_report.txt", "w") as f:
        f.write(report)
    print(f"Model tersimpan di {MODELS_DIR / 'clf_dakwaan.joblib'}")


if __name__ == "__main__":
    main()
