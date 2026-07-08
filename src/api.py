"""REST API ekstraksi informasi dokumen legal (FastAPI).

Jalankan:  uvicorn src.api:app --port 8000
Dokumentasi interaktif otomatis tersedia di /docs (Swagger UI).

Endpoint:
  GET  /health   -> status layanan & model
  POST /extract  -> payload JSON {"text": "..."} -> entitas + jenis dakwaan

Kontrak respons:
  200 -> {"status": "success", "data": {...}}
  400 -> {"status": "error", "message": "<penjelasan human-readable>"}
  500 -> {"status": "error", "message": "..."}  (kegagalan tak terduga)
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.pipeline import PipelineError, extract, load_models

app = FastAPI(
    title="Legal Document Information Extraction API",
    description="Ekstraksi entitas putusan pengadilan Indonesia "
                "(CRF NER + SVM klasifikasi jenis dakwaan).",
    version="1.0.0",
)


class ExtractRequest(BaseModel):
    text: str = Field(..., description="Isi teks dokumen putusan",
                      json_schema_extra={"example": "putusan nomor 325/pid.b/2015/pn bwi demi keadilan ..."})
    include_tokens: bool = Field(
        False, description="Sertakan daftar token & span mentah pada respons")


@app.get("/health")
def health() -> dict:
    try:
        ner, clf = load_models()
        return {"status": "ok", "ner_model": ner is not None,
                "classifier_model": clf is not None}
    except Exception as exc:  # model belum dilatih / file korup
        return {"status": "degraded", "detail": str(exc)}


@app.post("/extract")
def extract_endpoint(req: ExtractRequest) -> JSONResponse:
    # Containment unit: input tidak valid TIDAK boleh membuat server crash;
    # pengguna menerima pesan kesalahan yang bisa dipahami manusia.
    try:
        result = extract(req.text)
    except PipelineError as exc:
        return JSONResponse(status_code=400,
                            content={"status": "error", "message": str(exc)})
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"status": "error",
                     "message": f"Kesalahan internal tak terduga: {exc}"})

    if not req.include_tokens:
        result.pop("tokens", None)
        result.pop("spans", None)
    return JSONResponse(status_code=200,
                        content={"status": "success", "data": result})
