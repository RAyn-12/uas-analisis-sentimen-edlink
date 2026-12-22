"""LANGKAH 2: (setelah label manual terisi) preprocessing -> split -> TF-IDF -> simpan artefak."""
import json, hashlib, platform, warnings
warnings.filterwarnings("ignore", category=UserWarning)
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from nlp_utils import preprocess

# ---------------- Konfigurasi ----------------
SEED = 42
NEGATION_JOIN = True
N_FOLDS = 20            # 20 fold: test=3 (15%), val=3 (15%), train=14 (70%)
N_TEST_FOLDS, N_VAL_FOLDS = 3, 3
LABELS = ["negatif", "netral", "positif"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b", lowercase=False)

BASE = Path(__file__).resolve().parent
DATA, ART = BASE / "data", BASE / "artifacts"
ART.mkdir(exist_ok=True)
ANNOT, CLEAN = DATA / "annotation_sample.csv", DATA / "clean.csv"

# ---------------- 1. Muat label ----------------
ann = pd.read_csv(ANNOT, dtype={"label_manual": "string"})
ann["label_manual"] = ann["label_manual"].str.strip().str.lower()
n_filled = ann["label_manual"].notna().sum()
print(f"Baris berlabel manual: {n_filled} dari {len(ann)}")

if n_filled > 0:
    bad = set(ann["label_manual"].dropna()) - set(LABELS)
    assert not bad, f"Label tidak valid: {bad}. Gunakan hanya {LABELS}"
    data = ann.dropna(subset=["label_manual"]).copy()
    data["label"] = data["label_manual"]
    source = "manual"
    ct = pd.crosstab(data["label_manual"], data["label_rating"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    print("\nLabel manual (baris) vs label rating (kolom):\n", ct)
    print(f"Kesesuaian: {(data['label_manual'] == data['label_rating']).mean():.1%}")
    ct.to_csv(ART / "label_manual_vs_rating.csv")
else:
    print("\n[PERINGATAN] label_manual kosong -> memakai label dari RATING (hanya untuk uji coba, bukan untuk laporan).")
    data = ann.copy(); data["label"] = data["label_rating"]; source = "rating"

data = data.reset_index(drop=True)
print("\nDistribusi label:\n", data["label"].value_counts().reindex(LABELS))

# ---------------- 2. Preprocessing ----------------
data["tokens"] = data["content_anon"].map(lambda t: preprocess(t, NEGATION_JOIN))
data["clean_text"] = data["tokens"].map(" ".join)
data["n_tokens"] = data["tokens"].map(len)
empty = data["clean_text"].str.strip() == ""
print(f"\nKosong setelah preprocessing (dibuang): {empty.sum()}")
data = data[~empty].reset_index(drop=True)
print("Token p95 / maks:", int(data["n_tokens"].quantile(.95)), "/", int(data["n_tokens"].max()))

# ---------------- 3. Split tanpa kebocoran ----------------
data["group"] = data["clean_text"].map(lambda s: hashlib.md5(s.encode()).hexdigest()[:10])
data["fold"] = -1
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, idx) in enumerate(sgkf.split(data, data["label"], groups=data["group"])):
    data.loc[idx, "fold"] = k
data["split"] = data["fold"].map(lambda f: "test" if f < N_TEST_FOLDS else ("val" if f < N_TEST_FOLDS + N_VAL_FOLDS else "train"))

summary = pd.crosstab(data["split"], data["label"]).reindex(index=["train", "val", "test"], columns=LABELS, fill_value=0)
summary["total"] = summary.sum(axis=1)
print("\nJumlah per split dan label:\n", summary)
assert (data.groupby("group")["split"].nunique() == 1).all(), "Ada grup teks yang melintasi split!"
print("OK: tidak ada teks duplikat yang melintasi split.")

split_info = {
    "seed": SEED, "label_source": source, "labels": LABELS, "n_folds": N_FOLDS,
    "method": "StratifiedGroupKFold (group = hash clean_text)",
    "counts": {s: int((data["split"] == s).sum()) for s in ["train", "val", "test"]},
    "ids": {s: data.loc[data["split"] == s, "id"].tolist() for s in ["train", "val", "test"]},
}
(ART / "split_indices.json").write_text(json.dumps(split_info))
data.drop(columns=["tokens"]).to_csv(CLEAN, index=False, encoding="utf-8-sig")

# ---------------- 4. TF-IDF (fit HANYA di train) ----------------
tr, va, te = (data[data["split"] == s] for s in ["train", "val", "test"])
vec = TfidfVectorizer(**TFIDF_PARAMS)
X_train = vec.fit_transform(tr["clean_text"])
X_val, X_test = vec.transform(va["clean_text"]), vec.transform(te["clean_text"])
y_train, y_val, y_test = (d["label"].map(LABEL2ID).to_numpy() for d in (tr, va, te))
vocab = vec.get_feature_names_out()

print("\nUkuran matriks:")
for n_, X in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
    print(f"  {n_}: {X.shape}  sparsitas={1 - X.nnz / (X.shape[0] * X.shape[1]):.2%}")
print("Ukuran kosakata:", len(vocab))
print("30 fitur pertama:", list(vocab[:30]))
print("Fitur negasi (contoh):", [v for v in vocab if v.startswith(("tidak_", "belum_", "kurang_", "bukan_"))][:15])
idf = pd.Series(vec.idf_, index=vocab).sort_values()
print("10 fitur IDF terendah:\n", idf.head(10).round(3).to_string())
for lab in LABELS:
    m = y_train == LABEL2ID[lab]
    if m.sum():
        s = np.asarray(X_train[m].sum(axis=0)).ravel()
        print(f"Fitur teratas kelas {lab}:", [vocab[i] for i in s.argsort()[::-1][:8]])

for n_, X in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
    sparse.save_npz(ART / f"{n_}.npz", X)
for n_, y in [("y_train", y_train), ("y_val", y_val), ("y_test", y_test)]:
    np.save(ART / f"{n_}.npy", y)
joblib.dump(vec, ART / "tfidf_vectorizer.pkl")
(ART / "vocabulary.json").write_text(json.dumps(list(vocab), ensure_ascii=False))
(ART / "tfidf_params.json").write_text(json.dumps(
    {**TFIDF_PARAMS, "ngram_range": list(TFIDF_PARAMS["ngram_range"]), "negation_join": NEGATION_JOIN,
     "label_map": LABEL2ID, "seed": SEED}, indent=2))

# ---------------- 5. Contoh sebelum/sesudah ----------------
CASES = {
    "negasi": data["content_anon"].str.contains(r"\b(?:tidak|gak|ga|nggak|tdk|bukan|belum)\b", case=False, regex=True),
    "slang/singkatan": data["content_anon"].str.contains(r"\b(?:gk|bgt|yg|udh|blm|tp|krn|krna|pdhal|lngsng|gabisa|lemot)\b", case=False, regex=True),
    "huruf berulang": data["content_anon"].str.contains(r"([A-Za-z])\1{2,}", regex=True),
    "campuran Inggris": data["content_anon"].str.contains(r"\b(?:bug|loading|good|bad|worst|nice|error|login|update)\b", case=False, regex=True),
    "emoji/simbol": data["content_anon"].str.contains(r"[^\w\s\.,!\?\-:;'\"()\[\]/]", regex=True),
    "bintang tinggi tapi negatif": (data["score"] >= 4) & (data["label"] == "negatif"),
    "sangat pendek": data["n_tokens"] <= 2,
}
picked, used = [], set()
for name, mask in CASES.items():
    cand = data[mask & ~data["id"].isin(used)]
    if len(cand):
        r = cand.sample(1, random_state=SEED).iloc[0]; used.add(r["id"]); picked.append((name, r))
extra = data[~data["id"].isin(used)].sample(max(0, 8 - len(picked)), random_state=SEED)
picked += [("acak", r) for _, r in extra.iterrows()]
ex = pd.DataFrame([{"kasus": n_, "id": r["id"], "rating": r["score"], "label": r["label"],
                    "sebelum": r["content_anon"], "sesudah": r["clean_text"]} for n_, r in picked])
ex.to_csv(ART / "before_after_examples.csv", index=False, encoding="utf-8-sig")
print("\n===== CONTOH SEBELUM / SESUDAH =====")
for _, e in ex.iterrows():
    print(f"[{e['kasus']}] rating={e['rating']} label={e['label']}\n  sebelum: {e['sebelum']}\n  sesudah: {e['sesudah']}\n")

# ---------------- 6. Pemeriksaan kebocoran + manifest ----------------
ids = {s: set(split_info["ids"][s]) for s in ["train", "val", "test"]}
assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
assert set(TfidfVectorizer(**TFIDF_PARAMS).fit(tr["clean_text"]).get_feature_names_out()) == set(vocab), "Kosakata bukan dari train saja!"
print("OK: ID tidak tumpang tindih, kosakata berasal dari train saja.")

lines = []
for p in ["pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "joblib"]:
    try: lines.append(f"{p}=={version(p)}")
    except PackageNotFoundError: lines.append(p)
(BASE / "requirements.txt").write_text("\n".join(lines) + "\n")
files = sorted(p for p in ART.glob("*.*")) + [CLEAN, ANNOT, DATA / "raw_reviews.csv"]
(ART / "manifest.json").write_text(json.dumps({
    "seed": SEED, "python": platform.python_version(), "label_source": source, "n_total": int(len(data)),
    "split_counts": split_info["counts"],
    "files": {str(p.relative_to(BASE)): hashlib.md5(p.read_bytes()).hexdigest()[:12] for p in files if p.exists()},
}, indent=2))
print("\nSelesai. Artefak ada di:", ART)
