# Analisis Sentimen Ulasan Edlink di Google Play Store (TF-IDF)

Project UTS Pemrosesan Bahasa Alami (MKP04), UHN I Gusti Bagus Sugriwa Denpasar.
Penulis: I Made Raynaldo Darmayuda (NIM 2313231024), kelas IF23A.

Tautan kode dan artefak (Google Drive): https://drive.google.com/drive/folders/12ssOOcE0Z5wy0i42oKkXFNpvrXwMISSl?usp=sharing

## Isi
Persiapan data dan representasi teks (TF-IDF) untuk analisis sentimen tiga kelas
(negatif, netral, positif) pada ulasan aplikasi Edlink. UTS tidak memuat pelatihan atau skor model.

## Cara menjalankan
1. Python 3.x, lalu: `pip install -r requirements.txt`
2. (Opsional) `python scrape_edlink.py`   # data mentah sudah tersedia di data/raw_reviews.csv
3. `python step1_prepare_annotation.py`   # EDA dan sampel anotasi
4. Label ada di `data/annotation_sample.csv` (kolom `label_manual`)
5. `python step2_build_dataset.py`        # praproses, split, TF-IDF
6. `python inspect_artifacts.py`          # tampilkan isi artefak di terminal

Seed: 42. Versi pustaka: `requirements.txt` dan `artifacts/manifest.json`.

## Struktur folder
- `scrape_edlink.py`, `step1_prepare_annotation.py`, `step2_build_dataset.py`, `inspect_artifacts.py`, `nlp_utils.py`
- `data/`: `raw_reviews.csv`, `annotation_sample.csv`, `clean.csv`
- `artifacts/`: matriks TF-IDF (`X_*.npz`), label (`y_*.npy`), `tfidf_vectorizer.pkl`,
  `vocabulary.json`, `tfidf_params.json`, `split_indices.json`, `before_after_examples.csv`,
  `label_manual_vs_rating.csv`, `ringkasan_artefak.txt`, `manifest.json`

## Lokasi hasil utama
- Data olahan dan kolom split: `data/clean.csv`
- Indeks split dan seed: `artifacts/split_indices.json`
- Matriks TF-IDF: `artifacts/X_train.npz`, `X_val.npz`, `X_test.npz`
- Vectorizer dan kosakata: `artifacts/tfidf_vectorizer.pkl`, `artifacts/vocabulary.json`

## Sumber data dan bantuan AI
Data: ulasan publik Edlink (package ID `id.co.sevima.edlink`) di Google Play Store,
diambil 29 Oktober 2026, untuk tujuan akademik. Nama pengguna dan foto profil tidak disimpan.
Bantuan AI (Claude, Anthropic): penulisan kode, usulan label awal, dan draf laporan.
Verifikasi penulis dijelaskan di laporan (bagian 4.5 dan 12).

Catatan: `tfidf_vectorizer.pkl` adalah file pickle, hanya buka dari sumber yang dipercaya.