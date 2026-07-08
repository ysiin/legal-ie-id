"""Ekstraksi fitur token untuk model CRF.

CRF tidak menerima teks mentah; setiap token direpresentasikan sebagai
sekumpulan fitur diskrit hasil rekayasa (feature engineering). Fitur
dirancang berdasarkan pola dokumen putusan pengadilan Indonesia:

- Identitas kata & sufiks     : kata itu sendiri dan 2-3 huruf terakhir
                                (menangkap morfologi, mis. "-nya", "-kan").
- Bentuk kata (word shape)    : angka murni, mengandung angka, mengandung
                                '/', '.', '-' — kuat untuk Nomor Putusan,
                                tanggal, dan pasal ("372", "125/pid.b/...").
- Kata kunci legal            : token pemicu di sekitar entitas, mis.
                                "terdakwa", "hakim", "saksi", "pasal",
                                "pengadilan" — konteks paling informatif.
- Konteks jendela +-2         : fitur kata tetangga, karena label entitas
                                sangat ditentukan frasa di sekitarnya
                                ("hakim ketua : <NAMA>").
- Posisi relatif dalam chunk  : awal/akhir sekuens.
"""

from __future__ import annotations

LEGAL_KEYWORDS = {
    "terdakwa", "saksi", "hakim", "ketua", "anggota", "panitera", "jaksa",
    "penuntut", "pengacara", "advokat", "pengadilan", "negeri", "putusan",
    "nomor", "pasal", "undang", "uu", "kuhp", "dakwaan", "tuntutan",
    "menuntut", "menjatuhkan", "pidana", "penjara", "denda", "tanggal",
    "melanggar", "perkara", "umum", "pengganti", "kurungan",
}


def _word_features(word: str, prefix: str) -> dict:
    return {
        f"{prefix}word": word,
        f"{prefix}suffix3": word[-3:],
        f"{prefix}is_digit": word.isdigit(),
        f"{prefix}has_digit": any(c.isdigit() for c in word),
        f"{prefix}has_slash": "/" in word,
        f"{prefix}has_dot": "." in word,
        f"{prefix}is_punct": not any(c.isalnum() for c in word),
        f"{prefix}is_keyword": word in LEGAL_KEYWORDS,
    }


def token_to_features(tokens: list[str], i: int) -> dict:
    """Fitur untuk token ke-i dalam satu sekuens."""
    word = tokens[i]
    feats = {"bias": 1.0, "suffix2": word[-2:], "len": min(len(word), 15)}
    feats.update(_word_features(word, ""))

    if i > 0:
        feats.update(_word_features(tokens[i - 1], "-1:"))
    else:
        feats["BOS"] = True
    if i > 1:
        feats["-2:word"] = tokens[i - 2]

    if i < len(tokens) - 1:
        feats.update(_word_features(tokens[i + 1], "+1:"))
    else:
        feats["EOS"] = True
    if i < len(tokens) - 2:
        feats["+2:word"] = tokens[i + 2]

    return feats


def sequence_to_features(tokens: list[str]) -> list[dict]:
    return [token_to_features(tokens, i) for i in range(len(tokens))]
