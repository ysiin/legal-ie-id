"""Aplikasi Streamlit: Ekstraksi Informasi Otomatis Dokumen Legal.

Jalankan:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import streamlit as st

from src.pipeline import PipelineError, extract, load_models

ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "data" / "processed" / "contoh_putusan.txt"
REPORTS_DIR = ROOT / "reports"

# Warna sorotan per kelompok entitas (latar pastel, teks gelap agar terbaca).
ENTITY_COLORS = {
    "Nama Terdakwa": "#ffd6d6", "Nama Saksi": "#ffe9c7",
    "Nama Hakim Ketua": "#d6e8ff", "Nama Hakim Anggota": "#e2efff",
    "Nama Panitera": "#e8ddff", "Nama Jaksa": "#dcd6ff",
    "Nama Pengacara": "#f3d6ff", "Nama Pengadilan": "#c9f2e4",
    "Nomor Putusan": "#c7f0c7", "Tingkat Kasus": "#e4f7d2",
    "Jenis Perkara": "#fff3b8", "Jenis Dakwaan": "#ffe3f0",
    "Jenis Amar": "#ffdff5", "Tanggal Kejadian": "#d2f0f7",
    "Tanggal Putusan": "#c4e9f2", "Melanggar UU (Dakwaan)": "#f2e3c4",
    "Melanggar UU (Tuntutan)": "#eeddc0", "Melanggar UU (Pertimbangan Hukum)": "#e9d6b8",
    "Tuntutan Hukuman": "#f7d2d2", "Putusan Hukuman": "#f2c4c4",
}


def read_uploaded_file(uploaded) -> str:
    """Containment unit: file selain .txt/.pdf ditolak dengan pesan yang
    bisa dipahami manusia — server tidak boleh crash karena format salah."""
    name = uploaded.name.lower()
    if name.endswith(".txt"):
        try:
            return uploaded.getvalue().decode("utf-8", errors="replace")
        except Exception as exc:
            raise PipelineError(f"File teks tidak bisa dibaca: {exc}")
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(uploaded.getvalue()))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if not text.strip():
                raise PipelineError(
                    "PDF ini tidak mengandung teks yang bisa diekstrak "
                    "(kemungkinan hasil scan gambar). Gunakan PDF hasil "
                    "ekspor digital atau salin teksnya secara manual.")
            return text
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"PDF tidak valid atau korup: {exc}")
    raise PipelineError(
        f"Format file '{uploaded.name}' tidak didukung. "
        "Unggah file .txt atau .pdf berisi teks putusan.")


def highlight_html(tokens: list[str], spans: list[dict], limit: int = 4000) -> str:
    """Render token dengan sorotan warna per entitas."""
    marks = {}
    for s in spans:
        if s["start"] >= limit:
            continue
        marks[s["start"]] = (s["end"], s["label"])
    parts, i, n = [], 0, min(len(tokens), limit)
    while i < n:
        if i in marks:
            end, label = marks[i]
            color = ENTITY_COLORS.get(label, "#eeeeee")
            chunk = " ".join(tokens[i:end])
            parts.append(
                f'<mark style="background:{color};color:#1a1a1a;padding:1px 4px;'
                f'border-radius:4px;">{chunk}'
                f'<sup style="font-size:0.62em;color:#555;"> {label}</sup></mark>')
            i = end
        else:
            parts.append(tokens[i])
            i += 1
    suffix = " <i>… (tampilan dipotong)</i>" if len(tokens) > limit else ""
    return f'<div style="line-height:2.0;">{" ".join(parts)}{suffix}</div>'


def load_metrics(name: str) -> dict | None:
    path = REPORTS_DIR / name
    if path.exists():
        return json.loads(path.read_text())
    return None


st.set_page_config(page_title="Ekstraksi Dokumen Legal", page_icon="⚖️",
                   layout="wide")
st.title("⚖️ Ekstraksi Informasi Otomatis Dokumen Legal")
st.caption("CRF Named Entity Recognition + SVM klasifikasi jenis dakwaan · "
           "Dataset IndoLER (993 putusan Mahkamah Agung RI)")

with st.sidebar:
    st.header("Tentang Sistem")
    st.markdown(
        "Sistem mengorkestrasi **2 teknik AI**:\n"
        "1. **CRF (Conditional Random Fields)** — mengekstrak 20 jenis "
        "entitas legal (nama terdakwa, hakim, nomor putusan, pasal, dll.)\n"
        "2. **Linear SVM + TF-IDF** — mengklasifikasi jenis dakwaan; jumlah "
        "pasal hasil ekstraksi CRF menjadi salah satu fiturnya.")
    m_ner = load_metrics("metrics_ner.json")
    m_clf = load_metrics("metrics_classifier.json")
    if m_ner:
        st.subheader("Performa NER (test set)")
        st.markdown(f"- Precision: **{m_ner['precision']:.3f}**\n"
                    f"- Recall: **{m_ner['recall']:.3f}**\n"
                    f"- F1-score: **{m_ner['f1']:.3f}**")
    if m_clf:
        st.subheader("Performa Klasifikasi")
        st.markdown(f"- Akurasi SVM: **{m_clf['svm_accuracy']:.3f}**\n"
                    f"- Macro F1: **{m_clf['svm_macro_f1']:.3f}**\n"
                    f"- Baseline NB: {m_clf['baseline_nb_accuracy']:.3f}")

try:
    load_models()
except Exception:
    st.error("Model belum tersedia. Jalankan training terlebih dahulu: "
             "`python -m src.train_ner` lalu `python -m src.train_classifier`.")
    st.stop()

tab_paste, tab_upload = st.tabs(["📋 Tempel Teks", "📄 Unggah File"])
text: str | None = None
error: str | None = None

with tab_paste:
    default = ""
    if st.button("Muat contoh putusan") and SAMPLE_PATH.exists():
        st.session_state["sample"] = SAMPLE_PATH.read_text()
    default = st.session_state.get("sample", "")
    pasted = st.text_area("Teks dokumen putusan", value=default, height=220,
                          placeholder="putusan nomor 325/pid.b/2015/pn bwi "
                                      "demi keadilan berdasarkan ketuhanan ...")
    if pasted.strip():
        text = pasted

with tab_upload:
    uploaded = st.file_uploader("Unggah dokumen (.txt / .pdf)",
                                type=None)  # validasi manual utk pesan ramah
    if uploaded is not None:
        try:
            text = read_uploaded_file(uploaded)
            st.success(f"File '{uploaded.name}' terbaca "
                       f"({len(text):,} karakter).")
        except PipelineError as exc:
            error = str(exc)

if error:
    st.error(error)

if st.button("🔎 Ekstrak Informasi", type="primary", disabled=not text):
    with st.spinner("Menganalisis dokumen — tokenisasi, ekstraksi entitas "
                    "(CRF), klasifikasi dakwaan (SVM) ..."):
        try:
            result = extract(text)
        except PipelineError as exc:
            st.error(f"Input tidak valid: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Terjadi kesalahan tak terduga: {exc}")
            st.stop()

    st.success(f"Selesai — {result['num_tokens']:,} token dianalisis, "
               f"{len(result['spans'])} entitas ditemukan.")

    if "jenis_dakwaan" in result:
        jd = result["jenis_dakwaan"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Jenis Dakwaan (prediksi SVM)", jd["label"].capitalize())
        c2.metric("Skor Kepercayaan", f"{jd['confidence']:.1%}")
        c3.metric("Pasal dakwaan terdeteksi (CRF)",
                  jd["n_pasal_dakwaan_terdeteksi"])

    col_ent, col_doc = st.columns([2, 3])
    with col_ent:
        st.subheader("Entitas Terekstrak")
        for label, values in sorted(result["entities"].items()):
            color = ENTITY_COLORS.get(label, "#eeeeee")
            chips = " ".join(
                f'<span style="background:{color};color:#1a1a1a;padding:2px 8px;'
                f'border-radius:10px;margin:2px;display:inline-block;">{v}</span>'
                for v in values[:12])
            extra = f" (+{len(values)-12} lainnya)" if len(values) > 12 else ""
            st.markdown(f"**{label}**<br>{chips}{extra}",
                        unsafe_allow_html=True)
        api_payload = {k: v for k, v in result.items() if k != "tokens"}
        st.download_button(
            "⬇️ Unduh hasil (JSON)",
            json.dumps(api_payload, indent=2, ensure_ascii=False),
            file_name="hasil_ekstraksi.json", mime="application/json")

    with col_doc:
        st.subheader("Dokumen dengan Sorotan Entitas")
        st.markdown(highlight_html(result["tokens"], result["spans"]),
                    unsafe_allow_html=True)
