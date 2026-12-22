"""Fungsi bersama: anonimisasi + preprocessing. Dipakai ulang di UAS (import nlp_utils)."""
import re

# ---------------- Anonimisasi ----------------
PATTERNS = [
    (re.compile(r"https?://\S+|www\.\S+"), "[URL]"),
    (re.compile(r"[\w\.\-]+@[\w\.\-]+\.\w+"), "[EMAIL]"),
    (re.compile(r"@\w+"), "[USER]"),
    (re.compile(r"(?:\+?62|0)8[\d\s\-]{8,13}"), "[HP]"),
    (re.compile(r"\b\d{8,}\b"), "[NIM]"),
]

def anonymize(text):
    for pat, tok in PATTERNS:
        text = pat.sub(tok, text)
    return text

# ---------------- Kamus slang ----------------
SLANG = {
    # negasi
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "tdk": "tidak", "tak": "tidak", "g": "tidak", "kagak": "tidak", "nda": "tidak",
    "gbs": "tidak bisa", "gabisa": "tidak bisa", "gabsa": "tidak bisa", "gbisa": "tidak bisa",
    "gaada": "tidak ada", "gada": "tidak ada",
    "blm": "belum", "blum": "belum", "jgn": "jangan", "bkn": "bukan",
    # singkatan umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "krna": "karena", "gegara": "gara-gara",
    "tp": "tapi", "tpi": "tapi", "jg": "juga", "jga": "juga", "sy": "saya", "gw": "saya", "gue": "saya", "gua": "saya", "aku": "saya",
    "bs": "bisa", "bsa": "bisa", "bisaa": "bisa", "sdh": "sudah", "udh": "sudah", "udah": "sudah", "sudh": "sudah",
    "aja": "saja", "doang": "saja", "bgt": "banget", "bngt": "banget", "bgd": "banget",
    "emg": "memang", "emang": "memang", "klo": "kalau", "kalo": "kalau", "klu": "kalau",
    "lg": "lagi", "lgi": "lagi", "trs": "terus", "trus": "terus", "mulu": "terus",
    "dr": "dari", "dlm": "dalam", "sm": "sama", "org": "orang", "hrs": "harus", "pke": "pakai", "pake": "pakai",
    "mhs": "mahasiswa", "dsn": "dosen", "tgs": "tugas",
    "pdhal": "padahal", "pdhl": "padahal", "lngsng": "langsung", "bnyak": "banyak", "smpe": "sampai",
    "sprti": "seperti", "sperti": "seperti", "mbantu": "membantu", "seh": "sih", "minn": "min",
    "gimana": "bagaimana", "ilang": "hilang",
    # istilah teknis / informal
    "lemot": "lambat", "lelet": "lambat", "ngelag": "lag", "ngehang": "hang", "ngedow": "down",
    "eror": "error", "erorr": "error",
    "eor": "error",                                                       # <-- DIPERBAIKI ("eorrrrr" -> "eor" -> "error")
    "apk": "aplikasi", "app": "aplikasi", "apl": "aplikasi", "aplikasinya": "aplikasi",
    "mantul": "mantap", "mantab": "mantap", "oke": "ok", "okey": "ok", "okee": "ok",
}

NEGATION_WORDS = {"tidak", "bukan", "belum", "jangan", "tanpa", "kurang"}

# Stopword TERBATAS. Negasi & intensifier (banget, sangat, sekali) sengaja TIDAK dibuang.
# Kata "ada" sengaja TIDAK dimasukkan: "tidak ada" membawa makna negasi.   # <-- DIPERBAIKI
STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "itu", "ini", "untuk", "dengan", "pada", "saya", "kami", "kita",
    "atau", "adalah", "dalam", "oleh", "akan", "sebagai", "para", "nya", "si", "sih", "dong", "deh", "kok",
    "nih", "tuh", "lah", "kah", "pun", "ya", "yah", "lho", "loh", "mah",
}

BRACKET_TOKENS = re.compile(r"\[(?:url|email|hp|nim|user)\]")
REPEAT = re.compile(r"(.)\1{2,}")
NONALNUM = re.compile(r"[^a-z0-9\s]")

def preprocess(text, negation_join=True):
    """Kembalikan list token bersih."""
    t = str(text).lower()                    # case folding
    t = BRACKET_TOKENS.sub(" ", t)           # token anonimisasi
    t = REPEAT.sub(r"\1", t)                 # bagusss -> bagus
    t = NONALNUM.sub(" ", t)                 # simbol & emoji -> spasi
    toks = " ".join(SLANG.get(w, w) for w in t.split()).split()   # normalisasi slang
    toks = [w for w in toks if not w.isdigit() and len(w) > 1 and w not in STOPWORDS]
    if negation_join:                        # "tidak bisa" -> "tidak_bisa"
        out, i = [], 0
        while i < len(toks):
            if toks[i] in NEGATION_WORDS and i + 1 < len(toks):
                out.append(toks[i] + "_" + toks[i + 1]); i += 2
            else:
                out.append(toks[i]); i += 1
        toks = out
    return toks