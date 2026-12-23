"""Validasi silang 5 lipatan pada gabungan train + validation (rencana UTS bagian 8).
Data uji tidak dipakai. TF-IDF di-fit ulang di setiap lipatan agar tidak bocor.
Jalankan dari folder project: python validasi_silang.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent
SEED = 42
LABEL = {"negatif": 0, "netral": 1, "positif": 2}

df = pd.read_csv(BASE / "data" / "clean.csv", encoding="utf-8-sig", keep_default_na=False)
df = df[df["split"] != "test"]
# Teks yang identik setelah praproses dipakai sekali saja, supaya tidak melintasi lipatan.
df = df.drop_duplicates("group").reset_index(drop=True)
y = df["label"].map(LABEL).to_numpy()

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "Logistic Regression balanced (C=10)": lambda: LogisticRegression(
        C=10, class_weight="balanced", max_iter=1000, random_state=SEED),
    "Linear SVM (dipakai)": lambda: LinearSVC(max_iter=10000, random_state=SEED),
    "Linear SVM balanced (C=1)": lambda: LinearSVC(
        class_weight="balanced", max_iter=10000, random_state=SEED),
}

hasil = []
for nama, buat in MODELS.items():
    f1, rec_netral = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for latih, cek in cv.split(df, y):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                              token_pattern=r"(?u)\b\w+\b", lowercase=False)
        X_latih = vec.fit_transform(df["clean_text"].iloc[latih])
        X_cek = vec.transform(df["clean_text"].iloc[cek])
        pred = buat().fit(X_latih, y[latih]).predict(X_cek)
        f1.append(f1_score(y[cek], pred, average="macro"))
        rec_netral.append(recall_score(y[cek], pred, average=None, labels=[0, 1, 2])[1])
    hasil.append({"model": nama, "macro_f1_rata": round(np.mean(f1), 4),
                  "macro_f1_sd": round(np.std(f1, ddof=1), 4),
                  "recall_netral_rata": round(np.mean(rec_netral), 4)})

tabel = pd.DataFrame(hasil)
print("Jumlah data:", len(df), "| per kelas:", np.bincount(y).tolist())
print(tabel.to_string(index=False))
(BASE / "results").mkdir(exist_ok=True)
tabel.to_csv(BASE / "results" / "validasi_silang.csv", index=False)
