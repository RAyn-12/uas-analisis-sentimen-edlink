# -*- coding: utf-8 -*-
"""
UAS - RETRAIN MODEL V2 DENGAN UMPAN BALIK

Alur:
1. Memuat model V1.
2. Membaca matriks TF-IDF data latih awal.
3. Membaca label data latih awal.
4. Membaca koreksi pengguna dari log.
5. Mengubah koreksi menjadi fitur TF-IDF.
6. Menggabungkan data latih awal dan koreksi.
7. Melatih ulang model V2.
8. Menyimpan model dan bukti retrain.

Data validasi dan pengujian tidak digunakan
dalam proses pelatihan ulang.

Jalankan:
python retrain_with_feedback.py --replace
"""

import argparse
import json
import shutil

from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz, vstack
from sklearn.base import clone

from service import SentimentService, BASE


# ==================================================
# 1. KONFIGURASI
# ==================================================

LABEL_VALID = [
    "negatif",
    "netral",
    "positif"
]


# ==================================================
# 2. ARGUMEN COMMAND LINE
# ==================================================

def baca_argumen():

    parser = argparse.ArgumentParser(
        description="Pelatihan ulang model V2"
    )

    parser.add_argument(
        "--model-v1",
        default="models/v1"
    )

    parser.add_argument(
        "--model-v2",
        default="models/v2"
    )

    parser.add_argument(
        "--log",
        default="logs/log_demo.csv"
    )

    parser.add_argument(
        "--x-train",
        default="artifacts/X_train.npz"
    )

    parser.add_argument(
        "--y-train",
        default="artifacts/y_train.npy"
    )

    parser.add_argument(
        "--replace",
        action="store_true",
        help="Ganti V2 lama dengan membuat cadangan"
    )

    return parser.parse_args()


# ==================================================
# 3. MENCARI FOLDER MODEL V1
# ==================================================

def cari_model_v1(folder):

    path = BASE / folder

    if (path / "config.json").exists():
        return path

    if folder == "models/v1":

        alternatif = BASE / "models"

        if (alternatif / "config.json").exists():
            return alternatif

    raise FileNotFoundError(
        f"Konfigurasi model V1 tidak ditemukan: {path}"
    )


# ==================================================
# 4. MEMBACA DATA LATIH AWAL
# ==================================================

def baca_data_latih(args):

    path_x = BASE / args.x_train
    path_y = BASE / args.y_train

    if not path_x.is_file():
        raise FileNotFoundError(
            f"Matriks data latih tidak ditemukan: {path_x}"
        )

    if not path_y.is_file():
        raise FileNotFoundError(
            f"Label data latih tidak ditemukan: {path_y}"
        )

    X_train = load_npz(path_x).tocsr()

    # Mendukung array label numerik maupun string.
    y_train = np.load(
        path_y,
        allow_pickle=False
    ).reshape(-1)

    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Jumlah baris X_train dan y_train berbeda."
        )

    if X_train.shape[0] == 0:
        raise ValueError("Data latih awal kosong.")

    return X_train, y_train


# ==================================================
# 5. MEMBACA KOREKSI PENGGUNA
# ==================================================

def baca_koreksi(args):

    path = BASE / args.log

    if not path.is_file():
        raise FileNotFoundError(
            f"Log umpan balik tidak ditemukan: {path}"
        )

    df = pd.read_csv(
        path,
        dtype=str
    ).fillna("")

    kolom_wajib = [
        "input_anonim",
        "umpan_balik",
        "koreksi_label",
        "versi_model"
    ]

    for kolom in kolom_wajib:

        if kolom not in df.columns:
            raise ValueError(
                f"Kolom '{kolom}' tidak ada pada log."
            )

    # Normalisasi kolom
    df["versi_model"] = (
        df["versi_model"].str.lower().str.strip()
    )

    df["umpan_balik"] = (
        df["umpan_balik"].str.lower().str.strip()
    )

    df["koreksi_label"] = (
        df["koreksi_label"].str.lower().str.strip()
    )

    df["input_anonim"] = (
        df["input_anonim"].str.strip()
    )

    # Ambil koreksi dari model V1
    df = df[
        (df["versi_model"] == "v1")
        & (df["umpan_balik"].isin([
            "salah",
            "tidak sesuai"
        ]))
        & (df["koreksi_label"].isin(LABEL_VALID))
        & (df["input_anonim"] != "")
    ].copy()

    # Hanya gunakan prediksi yang valid
    if "status" in df.columns:

        df = df[
            df["status"]
            .str.lower()
            .str.strip()
            .eq("ok")
        ].copy()

    # Hindari koreksi yang sama dengan prediksi
    if "prediksi" in df.columns:

        prediksi = (
            df["prediksi"]
            .str.lower()
            .str.strip()
        )

        df = df[
            prediksi != df["koreksi_label"]
        ].copy()

    hasil = pd.DataFrame({
        "teks": df["input_anonim"],
        "label": df["koreksi_label"]
    })

    # Hindari koreksi identik yang berulang
    hasil = hasil.drop_duplicates(
        subset=["teks", "label"]
    )

    if hasil.empty:
        raise ValueError(
            "Tidak ditemukan koreksi V1 yang dapat digunakan. "
            "Berikan umpan balik 'Tidak sesuai' dengan "
            "label koreksi yang benar terlebih dahulu."
        )

    return hasil.reset_index(drop=True)


# ==================================================
# 6. KONVERSI LABEL KE FORMAT MODEL V1
# ==================================================

def label_ke_model(label, svc):

    for kelas in svc.model.classes_:

        if svc._nama_label(kelas) == label:
            return kelas

    raise ValueError(
        f"Label '{label}' tidak tersedia pada model V1."
    )


# ==================================================
# 7. EKSTRAKSI FITUR KOREKSI
# ==================================================

def ekstraksi_fitur(teks_list, svc):

    dokumen = []

    for teks in teks_list:

        tokens = svc._tokens(teks)

        dokumen.append(
            " ".join(tokens)
        )

    # Gunakan vectorizer V1.
    # Jangan melakukan fit ulang.
    return svc.vec.transform(dokumen).tocsr()


# ==================================================
# 8. MENYIMPAN MODEL V2
# ==================================================

def simpan_model(
    folder_v2,
    svc,
    model_v2,
    jumlah_awal,
    jumlah_koreksi
):

    folder_v2.mkdir(
        parents=True,
        exist_ok=True
    )

    # Simpan model hasil retrain
    joblib.dump(
        model_v2,
        folder_v2 / "model_terbaik.pkl"
    )

    # Simpan vectorizer yang sama dengan V1
    joblib.dump(
        svc.vec,
        folder_v2 / "tfidf_vectorizer.pkl"
    )

    # Simpan mapping label
    label_data = {
        "id2label": {
            str(k): v
            for k, v in svc.id2label.items()
        }
    }

    (folder_v2 / "label_map.json").write_text(
        json.dumps(
            label_data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Salin konfigurasi V1
    cfg_v2 = dict(svc.cfg)

    cfg_v2["versi_model"] = "v2"

    cfg_v2["jumlah_data_latih_awal"] = jumlah_awal

    cfg_v2["jumlah_koreksi"] = jumlah_koreksi

    cfg_v2["jumlah_data_latih_v2"] = (
        jumlah_awal + jumlah_koreksi
    )

    cfg_v2["tanggal_retrain"] = (
        datetime.now().isoformat(timespec="seconds")
    )

    cfg_v2["metode_retrain"] = (
        "Pelatihan ulang menggunakan matriks data latih "
        "awal dan koreksi pengguna dengan vectorizer "
        "TF-IDF V1 yang tetap."
    )

    (folder_v2 / "config.json").write_text(
        json.dumps(
            cfg_v2,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


# ==================================================
# 9. PROGRAM UTAMA
# ==================================================

def main():

    args = baca_argumen()

    print("=" * 60)
    print("RETRAIN MODEL V2 DENGAN UMPAN BALIK")
    print("=" * 60)

    folder_v1 = cari_model_v1(
        args.model_v1
    )

    folder_v2 = BASE / args.model_v2

    if folder_v1.resolve() == folder_v2.resolve():
        raise ValueError(
            "Folder V1 dan V2 tidak boleh sama."
        )

    if folder_v2.exists() and not args.replace:
        raise FileExistsError(
            f"Folder V2 sudah ada: {folder_v2}\n"
            "Gunakan --replace untuk mengganti V2."
        )

    # ----------------------------------------------
    # Memuat model V1
    # ----------------------------------------------

    print("\nMemuat model V1...")

    svc = SentimentService(
        model_dir=str(folder_v1)
    )

    print("Model:", svc.cfg.get("model_terbaik"))
    print("Versi:", svc.versi)

    # ----------------------------------------------
    # Membaca data latih awal
    # ----------------------------------------------

    print("\nMembaca matriks data latih awal...")

    X_train, y_train = baca_data_latih(args)

    print("Ukuran X_train:", X_train.shape)
    print("Ukuran y_train:", y_train.shape)

    jumlah_fitur = len(
        svc.vec.get_feature_names_out()
    )

    if X_train.shape[1] != jumlah_fitur:
        raise ValueError(
            "Jumlah fitur X_train tidak sesuai "
            "dengan vectorizer V1."
        )

    # ----------------------------------------------
    # Membaca koreksi pengguna
    # ----------------------------------------------

    print("\nMembaca koreksi pengguna...")

    df_feedback = baca_koreksi(args)

    print("Jumlah koreksi:", len(df_feedback))

    # ----------------------------------------------
    # Ekstraksi fitur koreksi
    # ----------------------------------------------

    print("\nEkstraksi fitur koreksi...")

    X_feedback = ekstraksi_fitur(
        df_feedback["teks"].tolist(),
        svc
    )

    if X_train.shape[1] != X_feedback.shape[1]:
        raise ValueError(
            "Jumlah fitur data latih dan koreksi berbeda."
        )

    # Abaikan koreksi yang tidak memiliki fitur
    # yang dikenali oleh vectorizer V1.
    mask_valid = np.asarray(
        X_feedback.getnnz(axis=1) > 0
    ).reshape(-1)

    jumlah_dilewati = int(
        (~mask_valid).sum()
    )

    if jumlah_dilewati > 0:

        print(
            "Koreksi tanpa fitur yang dilewati:",
            jumlah_dilewati
        )

        X_feedback = X_feedback[mask_valid]

        df_feedback = (
            df_feedback.loc[mask_valid]
            .reset_index(drop=True)
        )

    if df_feedback.empty:
        raise ValueError(
            "Tidak ada koreksi dengan fitur "
            "yang dapat digunakan."
        )

    y_feedback = (
        df_feedback["label"]
        .apply(lambda label: label_ke_model(label, svc))
        .to_numpy()
    )

    # ----------------------------------------------
    # Menggabungkan data latih
    # ----------------------------------------------

    X_gabungan = vstack(
        [X_train, X_feedback],
        format="csr"
    )

    y_gabungan = np.concatenate(
        [y_train, y_feedback]
    )

    print("\nJumlah data latih awal:", len(y_train))
    print("Jumlah koreksi        :", len(y_feedback))
    print("Total data gabungan   :", len(y_gabungan))

    print("\nUkuran X gabungan:", X_gabungan.shape)
    print("Ukuran y gabungan:", y_gabungan.shape)

    print("\nDistribusi label gabungan:")

    print(
        pd.Series(y_gabungan).value_counts()
    )

    # ----------------------------------------------
    # Melatih ulang model
    # ----------------------------------------------

    print("\nMelatih ulang model V2...")

    model_v2 = clone(svc.model)

    model_v2.fit(
        X_gabungan,
        y_gabungan
    )

    print("Pelatihan V2 selesai.")

    # ----------------------------------------------
    # Membuat cadangan V2 lama
    # ----------------------------------------------

    if folder_v2.exists():

        waktu = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup = folder_v2.with_name(
            folder_v2.name + "_backup_" + waktu
        )

        shutil.copytree(
            folder_v2,
            backup
        )

        print("Cadangan V2:", backup)

    # ----------------------------------------------
    # Menyimpan model V2
    # ----------------------------------------------

    print("\nMenyimpan model V2...")

    simpan_model(
        folder_v2=folder_v2,
        svc=svc,
        model_v2=model_v2,
        jumlah_awal=len(y_train),
        jumlah_koreksi=len(y_feedback)
    )

    # ----------------------------------------------
    # Menyimpan bukti koreksi
    # ----------------------------------------------

    folder_results = BASE / "results"

    folder_results.mkdir(
        parents=True,
        exist_ok=True
    )

    df_feedback.to_csv(
        folder_results / "koreksi_digunakan_v2.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ----------------------------------------------
    # Hasil akhir
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("MODEL V2 BERHASIL DISIMPAN")
    print("=" * 60)

    print("Folder model :", folder_v2)
    print("Model        : model_terbaik.pkl")
    print("Vectorizer   : tfidf_vectorizer.pkl")
    print("Konfigurasi  : config.json")
    print("Mapping      : label_map.json")

    print("Data awal    :", len(y_train))
    print("Koreksi      :", len(y_feedback))
    print("Total        :", len(y_gabungan))

    print("\nSELESAI")


if __name__ == "__main__":

    try:
        main()

    except (
        FileNotFoundError,
        FileExistsError,
        ValueError
    ) as e:

        print("\n" + "=" * 60)
        print("PROSES RETRAIN DIHENTIKAN")
        print("=" * 60)
        print(e)

        raise SystemExit(1)