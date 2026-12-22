import os
import hashlib
import pandas as pd
from google_play_scraper import reviews, Sort

APP_ID = "id.co.sevima.edlink"   # package ID saja, BUKAN URL
TARGET = 600
ID_SALT = "uts-nlp-edlink"
LOCALES = [("id", "id"), ("en", "id"), ("en", "us")]   # urutan percobaan

os.makedirs("data", exist_ok=True)

rows, seen = [], set()
for lang, country in LOCALES:
    token = None
    while len(rows) < TARGET:
        batch, token = reviews(
            APP_ID,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=200,
            continuation_token=token,
        )
        if not batch:
            break
        for r in batch:
            if r["reviewId"] not in seen:
                seen.add(r["reviewId"])
                r["lang_scraped"] = f"{lang}-{country}"
                rows.append(r)
        print(f"[{lang}-{country}] terkumpul: {len(rows)}")
        if token is None:
            break
    if len(rows) >= TARGET:
        break

if not rows:
    raise SystemExit("Tidak ada ulasan didapat. Cek koneksi internet dan APP_ID.")

df = pd.DataFrame(rows).head(TARGET)

# Simpan hanya kolom yang perlu. userName dan userImage sengaja dibuang (privasi).
df = df[["reviewId", "content", "score", "at", "thumbsUpCount",
         "reviewCreatedVersion", "lang_scraped"]].copy()
df["id"] = df["reviewId"].map(
    lambda x: hashlib.sha256((ID_SALT + str(x)).encode()).hexdigest()[:12]
)
df = df.drop(columns=["reviewId"])
df["scraped_at"] = pd.Timestamp.now().strftime("%Y-%m-%d")

df.to_csv("data/raw_reviews.csv", index=False)
print("Selesai:", df.shape)
print("\nAsal lokal:")
print(df["lang_scraped"].value_counts())
print("\nDistribusi rating:")
print(df["score"].value_counts().sort_index())