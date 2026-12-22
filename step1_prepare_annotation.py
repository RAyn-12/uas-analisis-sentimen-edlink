"""LANGKAH 1: baca raw_reviews.csv -> EDA ringkas -> buat data/annotation_sample.csv untuk dilabeli manual."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from nlp_utils import anonymize

# ---------------- Konfigurasi ----------------
SEED = 42
ANNOT_N = 450          # jumlah ulasan yang akan dilabeli (maks = jumlah ulasan unik)

BASE = Path(__file__).resolve().parent
DATA, ART = BASE / "data", BASE / "artifacts"
FIG = ART / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RAW, ANNOT = DATA / "raw_reviews.csv", DATA / "annotation_sample.csv"

# ---------------- Muat & bersihkan ----------------
raw = pd.read_csv(RAW)
print("Ukuran data mentah:", raw.shape)
print("\nData kosong per kolom:\n", raw.isna().sum())

df = raw.copy()
df["content"] = df["content"].fillna("").astype(str)
df = df[df["content"].str.strip() != ""].copy()
df["content_anon"] = df["content"].map(anonymize)
print(f"\nUlasan yang diubah oleh anonimisasi: {(df['content'] != df['content_anon']).sum()}")

df["norm_key"] = df["content_anon"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
n_dup = df.duplicated("norm_key").sum()
print(f"Duplikat teks: {n_dup} ({n_dup/len(df):.1%}) | unik: {df['norm_key'].nunique()}")

df["n_word"] = df["content_anon"].str.split().str.len()
print("\nPanjang teks (kata):\n", df["n_word"].describe().round(1))
dist = df["score"].value_counts().sort_index()
print("\nDistribusi rating:\n", dist.to_frame("jumlah").assign(persen=(dist / len(df) * 100).round(1)))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
dist.plot.bar(ax=ax[0], color="#4C72B0"); ax[0].set_title("Distribusi rating"); ax[0].set_xlabel("Bintang")
df["n_word"].clip(upper=100).plot.hist(bins=30, ax=ax[1], color="#55A868"); ax[1].set_title("Panjang ulasan (kata)")
plt.tight_layout(); plt.savefig(FIG / "eda_rating_length.png", dpi=150)

# ---------------- Sampel anotasi ----------------
df["label_rating"] = df["score"].map(lambda s: "negatif" if s <= 2 else ("netral" if s == 3 else "positif"))
pool = df.drop_duplicates("norm_key")
n = min(ANNOT_N, len(pool))
sample = pool if n >= len(pool) else train_test_split(pool, train_size=n, stratify=pool["score"], random_state=SEED)[0]
sample = sample.sort_values("id")[["id", "content_anon", "score", "label_rating"]].copy()
sample["label_manual"] = ""

if ANNOT.exists():
    print(f"\n{ANNOT.name} sudah ada -> TIDAK ditimpa (label manualmu aman).")
else:
    sample.to_csv(ANNOT, index=False, encoding="utf-8-sig")   # utf-8-sig agar emoji/teks tampil benar di Excel
    print(f"\nDisimpan: {ANNOT} ({len(sample)} baris)")
print("\n>>> Buka file itu, isi kolom label_manual dengan: negatif / netral / positif, lalu SIMPAN sebagai CSV.")
print(">>> Setelah itu jalankan step2_build_dataset.py")
