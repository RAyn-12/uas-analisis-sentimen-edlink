"""Tampilkan isi artefak (file biner) di terminal + simpan ke artifacts/ringkasan_artefak.txt"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import sparse

BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
LABELS = ["negatif", "netral", "positif"]

class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s)
    def flush(self): self.o.flush(); self.f.flush()
sys.stdout = Tee(ART / "ringkasan_artefak.txt")

split = json.loads((ART / "split_indices.json").read_text())
params = json.loads((ART / "tfidf_params.json").read_text())
vocab = json.loads((ART / "vocabulary.json").read_text())
vec = joblib.load(ART / "tfidf_vectorizer.pkl")
X = {s: sparse.load_npz(ART / f"X_{s}.npz") for s in ["train", "val", "test"]}
y = {s: np.load(ART / f"y_{s}.npy") for s in ["train", "val", "test"]}

print("=" * 60); print("1. INFO UMUM"); print("=" * 60)
print("Seed         :", split["seed"])
print("Sumber label :", split["label_source"])
print("Metode split :", split["method"])
print("Parameter TF-IDF:", json.dumps(params, ensure_ascii=False))

print("\n" + "=" * 60); print("2. UKURAN MATRIKS & DISTRIBUSI LABEL"); print("=" * 60)
rows = []
for s in ["train", "val", "test"]:
    m = X[s]; cnt = np.bincount(y[s], minlength=3)
    rows.append({"split": s, "dokumen": m.shape[0], "fitur": m.shape[1],
                 "sparsitas": f"{1 - m.nnz / (m.shape[0] * m.shape[1]):.2%}",
                 **{l: int(c) for l, c in zip(LABELS, cnt)}})
print(pd.DataFrame(rows).to_string(index=False))
print("\nProporsi label (%):")
print(pd.DataFrame({s: (np.bincount(y[s], minlength=3) / len(y[s]) * 100).round(1) for s in X}, index=LABELS).T.to_string())

print("\n" + "=" * 60); print("3. KOSAKATA (di-fit hanya dari train)"); print("=" * 60)
print("Jumlah fitur:", len(vocab))
print("30 fitur pertama:", vocab[:30])
print("Fitur negasi (maks 20):", [v for v in vocab if v.startswith(("tidak_", "belum_", "kurang_", "bukan_", "jangan_"))][:20])
idf = pd.Series(vec.idf_, index=vocab).sort_values()
print("\n10 fitur paling umum (IDF terendah):"); print(idf.head(10).round(3).to_string())
print("\n10 fitur paling jarang (IDF tertinggi):"); print(idf.tail(10).round(3).to_string())

print("\n" + "=" * 60); print("4. FITUR PALING BERBOBOT PER KELAS (train)"); print("=" * 60)
for i, lab in enumerate(LABELS):
    m = y["train"] == i
    if m.sum():
        s = np.asarray(X["train"][m].sum(axis=0)).ravel()
        print(f"{lab:8}:", [vocab[j] for j in s.argsort()[::-1][:10]])

print("\n" + "=" * 60); print("5. CONTOH DOKUMEN (teks bersih -> fitur TF-IDF tak-nol)"); print("=" * 60)
clean = pd.read_csv(BASE / "data" / "clean.csv")
tr = clean[clean["split"] == "train"].reset_index(drop=True)
for i in range(3):
    row = X["train"][i]
    feats = sorted(((vocab[j], round(float(row[0, j]), 3)) for j in row.indices), key=lambda t: -t[1])
    print(f"\nDokumen train #{i} | label = {LABELS[y['train'][i]]}")
    print("  Teks asli  :", tr.loc[i, "content_anon"])
    print("  Teks bersih:", tr.loc[i, "clean_text"])
    print("  Fitur      :", feats)

print("\n" + "=" * 60); print("6. PRATINJAU MATRIKS (5 dokumen x 10 fitur teratas)"); print("=" * 60)
top = np.asarray(X["train"].sum(axis=0)).ravel().argsort()[::-1][:10]
print(pd.DataFrame(X["train"][:5][:, top].toarray().round(3), columns=[vocab[j] for j in top]).to_string())

print("\nTersimpan juga di:", ART / "ringkasan_artefak.txt")