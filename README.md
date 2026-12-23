**------------------------------UTS------------------------------**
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

**------------------------------UAS------------------------------**
# Analisis Sentimen Ulasan Edlink (Project UAS NLP, MKP04)

I Made Raynaldo Darmayuda (2313231024), IF23A. Lanjutan UTS: klasifikasi ulasan Google Play menjadi negatif, netral, positif dengan TF-IDF dan Linear SVM.

## Menjalankan aplikasi (tanpa latih ulang)
```
pip install -r requirements.txt
python -m streamlit run app_online.py
```
Pilih model V1 atau V2 di sidebar. Contoh: "gabisa login dari kemarin, notif juga telat terus" menghasilkan negatif. Input kosong ditolak.

## Berkas
- `nlp_utils.py`: preprocessing
- `scrape_edlink.py`, `step1_*`, `step2_*`, `step3_train_model.py`: pipeline offline
- `app_online.py`, `service.py`: pipeline online, log, umpan balik
- `retrain_with_feedback.py`: membuat V2 dari koreksi pengguna
- `bandingkan_v1_v2.py`: evaluasi V1 dan V2
- `models/v1`, `models/v2`: model, TF-IDF, pemetaan label, konfigurasi
- `artifacts/`: matriks TF-IDF dan label; `results/`: hasil evaluasi; `logs/`: log demo

## Versi model
- V1: hasil step3. Macro-F1 data uji 0,6953.
- V2: V1 + 1 koreksi pengguna (311 data latih). Macro-F1 data uji 0,6953 (tidak berubah). Kalimat koreksi termasuk data latih V2.

## Sumber, lisensi, bantuan AI
Data: ulasan publik Edlink (id.co.sevima.edlink), untuk tujuan akademik. Model dilatih sendiri dari data tersebut dengan scikit-learn (BSD-3-Clause).
Bantuan AI (Claude): penulisan kode, seluruh label sentimen (belum ditinjau manual), dan draf laporan.
