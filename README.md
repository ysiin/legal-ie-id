# ⚖️ Ekstraksi Informasi Otomatis Dokumen Legal

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-orange.svg)
![CRF](https://img.shields.io/badge/Model-CRF%20%2B%20SVM-green.svg)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-red.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Sistem AI end-to-end untuk **mengekstrak 20 jenis entitas penting dari putusan
pengadilan Indonesia secara otomatis** (nama terdakwa, hakim, nomor putusan,
pasal yang dilanggar, tuntutan & putusan hukuman, dll.) sekaligus
**mengklasifikasikan jenis dakwaan** (tunggal / alternatif / subsider).

> **UAS Artificial Intelligence (CIK4104/4) — Universitas Cakrawala, 2026.**
> Topik 9: *Ekstraksi Informasi Otomatis Dokumen Legal — Information
> Extraction untuk identifikasi entitas penting secara otomatis.*

---

## 1. Masalah & Tujuan Terukur

Satu dokumen putusan Mahkamah Agung memiliki median **±4.700 token** (belasan
halaman). Paralegal / peneliti hukum yang merekap data putusan secara manual
membutuhkan **±15–30 menit per dokumen** hanya untuk menyalin field standar
(pihak, pasal, vonis). Pada skala Direktori Putusan MA (jutaan dokumen),
proses manual mustahil dilakukan.

**Tujuan terukur:** mengekstrak entitas kunci sebuah putusan dalam **< 10
detik per dokumen** dengan **F1-score level entitas ≥ 0.80** pada test set,
sehingga waktu rekap turun > 95%.

**Hasil:** waktu ekstraksi **±0.4 detik/dokumen** ✅; F1 micro keseluruhan
0.748 dengan precision 0.862 — target F1 ≥ 0.80 **tercapai pada 12 dari 20
jenis entitas** termasuk semua field rekap utama (nomor putusan, terdakwa,
pengadilan, vonis), namun belum tercapai secara agregat karena dua entitas
sulit (analisis jujur di §5). ⚠️

## 2. Arsitektur & Orkestrasi 2 Teknik AI

```
                        ┌────────────────────────────────────────────┐
 INPUT LAYER            │  Streamlit UI  /  REST API (HTTP POST JSON) │
 (teks / .txt / .pdf)   └───────────────────┬────────────────────────┘
                                            ▼
 PREPROCESSING          case folding → tokenisasi (regex legal-aware)
                        → chunking ≤300 token (tidak memotong entitas)
                                            ▼
 INFERENCE   ┌──────────────────────────────────────────────────────┐
 (Teknik 1)  │  CRF — Named Entity Recognition (sklearn-crfsuite)   │
             │  20 jenis entitas legal, format IOB                  │
             └───────────────┬──────────────────────┬───────────────┘
                             │ entitas              │ jumlah span
                             │ terstruktur          │ "Melanggar UU (Dakwaan)"
                             ▼                      ▼
 (Teknik 2)  ┌──────────────────────────────────────────────────────┐
             │  Linear SVM + TF-IDF — klasifikasi jenis dakwaan     │
             │  (fitur: TF-IDF 1–2 gram  +  output entitas CRF)     │
             └───────────────────────────┬──────────────────────────┘
                                         ▼
 OUTPUT LAYER           JSON terstruktur: entities + jenis_dakwaan
                        + skor kepercayaan  (highlight visual di UI)
```

**Titik orkestrasinya** (output model A menjadi input model B): dakwaan
*tunggal* biasanya hanya menyebut **satu** pasal, sedangkan *alternatif* dan
*subsider* menyebut **beberapa** pasal. Jumlah span entitas `Melanggar UU
(Dakwaan)` yang diekstrak CRF menjadi fitur numerik tambahan bagi SVM, di
samping fitur TF-IDF.

## 3. Dataset

**[IndoLER](https://github.com/ir-nlp-csui/indoler)** (Nuranti & Yulianti,
2020, Fasilkom UI) — **993 dokumen putusan Mahkamah Agung RI** yang sudah
ditokenisasi dan dianotasi manual dengan **20 jenis entitas** dalam format
IOB, dengan split resmi train/val/test (695/30/268 dokumen). Sumber
dokumen: [Direktori Putusan MA](https://putusan3.mahkamahagung.go.id/).

Temuan EDA penting (lihat `notebooks/01_eda.ipynb`):

| Fakta | Angka | Konsekuensi desain |
|---|---|---|
| Total token | 5,9 juta | Training harus hemat memori (generator fitur) |
| Median panjang dokumen | 4.657 token | Dokumen dipecah per chunk ≤300 token |
| Token berlabel entitas | hanya ±1,7% | *Token accuracy* menyesatkan → evaluasi pakai **F1 level entitas** (seqeval) |
| Chunk tanpa entitas | 57% | Di-downsample ke 10% → training >2× lebih cepat tanpa membuang satu pun entitas |
| Label `verdict` | 947 guilty vs 46 lainnya | Terlalu timpang → klasifikasi memakai label **jenis dakwaan** (3 kelas seimbang) |

> ⚠️ `data/raw/indoler.json` (89 MB) **tidak di-commit** (lihat
> `.gitignore`). Unduh dengan:
> ```bash
> curl -L https://codeload.github.com/ir-nlp-csui/indoler/tar.gz/refs/heads/main -o /tmp/indoler.tar.gz
> tar xzf /tmp/indoler.tar.gz -C /tmp
> cp /tmp/indoler-main/data.json data/raw/indoler.json
> cp /tmp/indoler-main/*.ids.csv data/raw/
> ```

## 4. Proses & Alasan Pemilihan Model (The "Why")

### 4.1 Teknik 1 — CRF untuk NER

**Mengapa CRF, bukan Naive Bayes / SVM per kata?** NER adalah masalah
*sequence labeling*: label sebuah token sangat bergantung pada label token
tetangganya (setelah frasa "hakim ketua" hampir pasti muncul nama orang;
token setelah `B-Nomor Putusan` kemungkinan besar `I-Nomor Putusan`).
Klasifikator per-token memutuskan setiap kata secara independen dan tidak
bisa menangkap ketergantungan ini. **Conditional Random Fields** (Lafferty
et al., 2001) memodelkan probabilitas *seluruh urutan label sekaligus*
p(y₁…yₙ | x₁…xₙ), sehingga menjadi standar emas ML klasik untuk NER —
tanpa butuh GPU, cocok untuk deployment Streamlit Cloud.

**Rekayasa fitur** (`src/features.py`) — CRF tidak menerima teks mentah;
setiap token direpresentasikan sebagai fitur diskrit yang dirancang dari
pola dokumen putusan Indonesia:

| Kelompok fitur | Contoh | Menangkap |
|---|---|---|
| Identitas & sufiks kata | `word=terdakwa`, `suffix3=kwa` | Leksikon & morfologi |
| Bentuk kata (word shape) | `has_slash`, `has_digit`, `is_digit` | `325/pid.b/2015/pn`, pasal `363`, tanggal |
| Kata kunci legal | `is_keyword` (terdakwa, hakim, pasal, …) | Token pemicu di sekitar entitas |
| Konteks jendela ±2 | `-1:word=nomor`, `+1:word=kuhp` | Frasa pembuka entitas ("putusan **nomor** …") |
| Posisi | `BOS`, `EOS` | Batas sekuens |

**Keputusan training yang penting** (semuanya berbasis eksperimen — angka
di mesin dev M-series, lihat `reports/`):

1. **Chunking ≤300 token** dengan titik potong hanya pada label `O` —
   dokumen 125 ribu token tidak muat sebagai satu sekuens; pemotongan tidak
   pernah membelah entitas (`src/preprocessing.py:chunk_sequence`).
2. **Downsampling chunk tanpa entitas ke 10%** — 57% chunk adalah narasi
   panjang tanpa satu pun entitas; membuangnya memangkas ±2,4 juta token
   dari training tanpa mengurangi contoh positif.
3. **Optimasi `l2sgd`, bukan L-BFGS atau Averaged Perceptron** — kami
   menguji ketiganya: AP gagal keluar dari solusi "semua-O" (F1 ≈ 0 karena
   99,5% token berlabel O); L-BFGS konvergen benar tetapi butuh ±50 menit
   pada korpus penuh; **SGD + regularisasi L2** memberikan kualitas setara
   L-BFGS dengan waktu training ±4× lebih cepat.
4. **Fitur di-stream lewat generator Python** — fitur 2 juta token tidak
   pernah menumpuk di memori Python; crfsuite menyalinnya ke struktur C++
   yang jauh lebih kompak.

### 4.2 Teknik 2 — TF-IDF + Linear SVM untuk klasifikasi jenis dakwaan

**Mengapa SVM linear?** Representasi TF-IDF (unigram+bigram, 30 ribu fitur)
menghasilkan ruang fitur *sparse* berdimensi sangat besar — kondisi di mana
SVM linear bekerja optimal karena mencari *hyperplane* pemisah dengan margin
maksimal dan tetap stabil pada dimensi tinggi. Model dibungkus
`CalibratedClassifierCV` agar menghasilkan **probabilitas terkalibrasi**
(skor kepercayaan pada respons API), dan dibandingkan dengan **baseline
Multinomial Naive Bayes** untuk membuktikan nilai tambahnya. Ketimpangan
kelas (365/337/128) ditangani dengan `class_weight="balanced"`.

**Evaluasi end-to-end yang jujur:** saat evaluasi test set, fitur jumlah
pasal dihitung dari **prediksi CRF** (kondisi produksi sebenarnya), bukan
dari label gold — sehingga metrik yang dilaporkan mencerminkan performa
pipeline utuh, termasuk kesalahan yang dirambatkan dari NER.

## 5. Hasil Evaluasi

> Metrik dihitung pada **test set resmi IndoLER (268 dokumen)** yang tidak
> pernah dilihat saat training. Detail per entitas ada di
> `reports/ner_classification_report.txt`.

**NER (CRF, l2sgd 60 iterasi, training 718 detik di CPU)**

| Metrik (level entitas, seqeval) | Skor |
|---|---|
| Precision (micro) | **0.862** |
| Recall (micro) | **0.661** |
| F1-score (micro) | **0.748** |
| Token accuracy | 0.990 *(dilaporkan hanya sebagai pembanding — menyesatkan karena 98% token berlabel O)* |

12 dari 20 jenis entitas mencapai F1 > 0.80; entitas terpenting untuk
rekap justru yang paling akurat:

| Entitas | Precision | Recall | F1 |
|---|---|---|---|
| Nama Pengadilan | 0.973 | 0.944 | **0.958** |
| Nomor Putusan | 0.962 | 0.933 | **0.947** |
| Nama Terdakwa | 0.958 | 0.916 | **0.936** |
| Tanggal Putusan | 0.936 | 0.821 | 0.875 |
| Putusan Hukuman | 0.852 | 0.891 | 0.871 |
| Nama Panitera | 0.943 | 0.806 | 0.869 |
| Tuntutan Hukuman | 0.840 | 0.783 | 0.811 |

**Klasifikasi jenis dakwaan (evaluasi end-to-end — fitur entitas dihitung
dari prediksi CRF, bukan label gold):**

| Model | Akurasi | Macro F1 |
|---|---|---|
| **Linear SVM (TF-IDF + fitur CRF)** | **0.744** | **0.619** |
| Baseline Multinomial NB (TF-IDF saja) | 0.671 | 0.472 |

SVM melampaui baseline +7,3 poin akurasi dan +14,7 poin macro F1 —
membuktikan nilai tambah orkestrasi fitur entitas CRF.

**Analisis kesalahan (kejujuran pada edge case)** — contoh kegagalan nyata
tersimpan di `reports/ner_errors.json`:

- **`Tanggal Kejadian` gagal total (F1 = 0.00)** meski `Tanggal Putusan`
  mencapai 0.875 — keduanya sama-sama tanggal! Bedanya: `Tanggal Putusan`
  selalu muncul dalam frasa baku ("diucapkan dalam sidang ... pada hari
  senin tanggal ..."), sedangkan `Tanggal Kejadian` tersebar di tengah
  narasi bebas dengan konteks yang sangat bervariasi. Ini menunjukkan
  keterbatasan fundamental fitur berbasis konteks lokal (jendela ±2 kata):
  entitas yang bergantung pemahaman wacana membutuhkan model dengan
  konteks lebih panjang (mis. IndoBERT).
- **`Nama Pengacara` (F1 = 0.05)** — hanya 342 contoh di seluruh korpus
  (bandingkan `Nama Saksi`: 3.948), plus 82% terdakwa tidak didampingi
  pengacara; contoh terlalu sedikit untuk dipelajari.
- **Recall < precision di hampir semua kelas** (0.66 vs 0.86 micro) —
  model "berhati-hati": lebih memilih tidak menandai daripada salah
  menandai. Untuk use case rekap legal, presisi tinggi memang lebih
  penting (data salah lebih berbahaya daripada data kosong yang bisa
  diisi manual).
- **Klasifikasi `subsider` lemah (F1 = 0.26)** — kelas minoritas (31
  dokumen test) dan secara linguistik mirip `alternatif` (sama-sama
  multi-pasal).

## 6. Struktur Repositori

```
uas_ai_2026/
├── data/
│   ├── raw/                  # dataset IndoLER (unduh manual, tidak di-commit)
│   └── processed/            # contoh dokumen untuk demo
├── models/                   # ner_crf.joblib, clf_dakwaan.joblib (hasil training)
├── notebooks/
│   └── 01_eda.ipynb          # eksplorasi dataset
├── reports/                  # metrik evaluasi, laporan per entitas, contoh error
├── src/
│   ├── preprocessing.py      # case folding, tokenisasi, chunking
│   ├── features.py           # rekayasa fitur token untuk CRF
│   ├── dataset.py            # loader IndoLER + split resmi
│   ├── train_ner.py          # training + evaluasi CRF
│   ├── train_classifier.py   # training + evaluasi SVM (vs baseline NB)
│   ├── pipeline.py           # orkestrasi inferensi CRF → SVM
│   └── api.py                # REST API (FastAPI)
├── app.py                    # aplikasi Streamlit
└── requirements.txt
```

## 7. Setup & Menjalankan

```bash
# 1. Clone & siapkan environment
git clone <repo-url> && cd uas_ai_2026
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Unduh dataset (lihat bagian Dataset di atas)

# 3. Training (urutannya penting: CRF dulu, karena SVM memakai output CRF)
python -m src.train_ner              # ±10–15 menit, CPU
python -m src.train_classifier      # ±2 menit

# 4a. Jalankan aplikasi Streamlit
streamlit run app.py

# 4b. Jalankan REST API
uvicorn src.api:app --port 8000     # Swagger UI di http://localhost:8000/docs
```

## 8. Dokumentasi REST API

### `GET /health`

```json
{ "status": "ok", "ner_model": true, "classifier_model": true }
```

### `POST /extract`

Request (`Content-Type: application/json`):

```json
{
  "text": "putusan nomor 334/pid.b/2018/pn bil demi keadilan berdasarkan ketuhanan yang maha esa pengadilan negeri bangil ...",
  "include_tokens": false
}
```

Respons **200 OK**:

```json
{
  "status": "success",
  "data": {
    "num_tokens": 4059,
    "entities": {
      "Nomor Putusan": ["334/pid.b/2018/pn bil"],
      "Nama Pengadilan": ["pengadilan negeri bangil"],
      "Nama Terdakwa": ["muhammad haidar firmanto bin susianto"],
      "Melanggar UU (Dakwaan)": ["pasal 363 ayat ( 1 ) ke-3 dan ke-5 kuhp"],
      "Tuntutan Hukuman": ["penjara selama 2 ( dua ) tahun"],
      "Putusan Hukuman": ["penjara selama 1 ( satu ) tahun dan 6 ( enam ) bulan"]
    },
    "jenis_dakwaan": {
      "label": "tunggal",
      "confidence": 0.91,
      "n_pasal_dakwaan_terdeteksi": 1
    }
  }
}
```

Respons **400 Bad Request** (input tidak valid — *human-readable, server
tidak crash*):

```json
{
  "status": "error",
  "message": "Dokumen terlalu pendek (2 token). Minimal 10 token."
}
```

Respons **422** dikembalikan otomatis oleh FastAPI bila payload tidak sesuai
skema (mis. field `text` tidak ada).

## 9. Keterbatasan yang Diketahui

- Model dilatih pada putusan **pidana** MA; performa pada jenis dokumen legal
  lain (kontrak, perjanjian) belum divalidasi.
- Tokenizer inferensi (regex) tidak 100% identik dengan tokenisasi korpus
  IndoLER, sehingga teks tempel-manual bisa sedikit menurunkan akurasi span.
- Entitas dengan konteks bebas (`Tanggal Kejadian`) atau contoh sedikit
  (`Nama Pengacara`) memiliki recall paling rendah — lihat analisis error.
- PDF hasil scan (gambar) tidak didukung; perlu OCR terlebih dahulu.

## 10. Referensi

1. Nuranti, E. Q., & Yulianti, E. (2020). *Legal Entity Recognition in
   Indonesian Court Decision Documents Using Named-Entity Recognition*.
   ICACSIS 2020. (Dataset IndoLER)
2. Lafferty, J., McCallum, A., & Pereira, F. (2001). *Conditional Random
   Fields: Probabilistic Models for Segmenting and Labeling Sequence Data*.
   ICML 2001.
3. Okazaki, N. (2007). *CRFsuite: a fast implementation of Conditional
   Random Fields*. — dokumentasi `sklearn-crfsuite`.
4. Scikit-learn Documentation: *Support Vector Machines* & *TF-IDF
   Vectorizer*.
5. Ramshaw, L., & Marcus, M. (1995). *Text Chunking using
   Transformation-Based Learning* (skema IOB).
6. seqeval: *A Python framework for sequence labeling evaluation*.

---

*Dibangun untuk UAS AI 2026 — Kelompok [isi nama kelompok], Kelas AI03.*
