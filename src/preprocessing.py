"""Preprocessing teks dokumen legal.

Tahapan yang diterapkan (mengikuti pipeline NLP standar):
1. Case folding  : seluruh teks diubah ke huruf kecil, konsisten dengan
                   korpus IndoLER yang juga sudah di-lowercase.
2. Tokenization  : pemecahan teks menjadi token. Regex dirancang agar token
                   khas dokumen legal tetap utuh, mis. nomor perkara
                   "325/pid.b/2015/pn" atau pasal "372".
3. Chunking      : dokumen putusan sangat panjang (median ~4.6rb token),
                   sehingga dipecah menjadi sekuens pendek agar training CRF
                   hemat memori. Pemecahan hanya dilakukan pada token
                   berlabel O supaya tidak memotong entitas.
"""

from __future__ import annotations

import re

# Token legal (mengandung '/', '.', '-') dipertahankan utuh; sisanya kata,
# angka, atau tanda baca tunggal.
_TOKEN_RE = re.compile(
    r"""
    [a-z0-9]+(?:[./-][a-z0-9.]+)+   # nomor perkara / tanggal / singkatan hukum
    | [a-z]+                        # kata
    | [0-9]+                        # angka
    | \S                            # tanda baca tunggal
    """,
    re.VERBOSE,
)

MAX_CHUNK_LEN = 300


def case_fold(text: str) -> str:
    """Case folding + normalisasi whitespace dan BOM."""
    return text.replace("﻿", " ").lower().strip()


def tokenize(text: str) -> list[str]:
    """Tokenisasi teks mentah menjadi daftar token lowercase."""
    return _TOKEN_RE.findall(case_fold(text))


def chunk_sequence(
    tokens: list[str],
    tags: list[str] | None = None,
    max_len: int = MAX_CHUNK_LEN,
) -> list[tuple[list[str], list[str] | None]]:
    """Pecah satu dokumen menjadi beberapa sekuens dengan panjang <= max_len.

    Titik potong digeser maju sampai bertemu token berlabel 'O' sehingga
    tidak ada entitas (B-/I-) yang terbelah antar chunk.
    """
    if tags is None:
        return [
            (tokens[i : i + max_len], None)
            for i in range(0, len(tokens), max_len)
        ]

    chunks: list[tuple[list[str], list[str] | None]] = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + max_len, n)
        # geser maju bila memotong entitas
        while end < n and tags[end] != "O":
            end += 1
        chunks.append((tokens[start:end], tags[start:end]))
        start = end
    return chunks
