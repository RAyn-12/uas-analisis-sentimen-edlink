# -*- coding: utf-8 -*-
"""
UAS - PERBANDINGAN MODEL V1 DAN V2

Evaluasi kedua model menggunakan data uji yang sama.
Metrik: accuracy, precision, recall, dan F1-score.
Hasil evaluasi disimpan di folder results.

Jalankan:
python bandingkan_v1_v2.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from service import SentimentService, BASE


# ==================================================
# 1. KONFIGURASI
# ==================================================

MODEL_V1 = BASE / "models" / "v1"
MODEL_V2 = BASE / "models" / "v2"

X_TEST = BASE / "artifacts" / "X_test.npz"
Y_TEST = BASE / "artifacts" / "y_test.npy"

FOLDER_HASIL = BASE / "results"


# ==================================================
# 2. MEMBACA DATA UJI
# ==================================================

def baca_data_uji():

    if not X_TEST.is_file():
        raise FileNotFoundError(
            f"Matriks data uji tidak ditemukan: {X_TEST}"
        )

    if not Y_TEST.is_file():
        raise FileNotFoundError(
            f"Label data uji tidak ditemukan: {Y_TEST}"
        )

    X_test = load_npz(X_TEST).tocsr()

    y_test = np.load(
        Y_TEST,
        allow_pickle=False
    ).reshape(-1)

    if X_test.shape[0] != len(y_test):
        raise ValueError(
            "Jumlah baris X_test dan y_test berbeda."
        )

    if len(y_test) == 0:
        raise ValueError("Data uji kosong.")

    return X_test, y_test


# ==================================================
# 3. MEMUAT MODEL
# ==================================================

def muat_model(folder):

    if not (folder / "config.json").is_file():
        raise FileNotFoundError(
            f"Konfigurasi model tidak ditemukan: {folder}"
        )

    return SentimentService(
        model_dir=str(folder)
    )


# ==================================================
# 4. EVALUASI SATU MODEL
# ==================================================

def evaluasi_model(nama, svc, X_test, y_test):

    if hasattr(svc.model, "n_features_in_"):
        if svc.model.n_features_in_ != X_test.shape[1]:
            raise ValueError(
                f"Jumlah fitur data uji tidak sesuai "
                f"dengan model {nama}."
            )

    kelas = list(svc.model.classes_)

    if not set(np.unique(y_test)).issubset(set(kelas)):
        raise ValueError(
            f"Ada label data uji yang tidak dikenal "
            f"oleh model {nama}."
        )

    y_pred = svc.model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=kelas,
            average="macro",
            zero_division=0
        )
    )

    _, _, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=kelas,
            average="weighted",
            zero_division=0
        )
    )

    nama_kelas = [
        svc._nama_label(k)
        for k in kelas
    ]

    laporan = classification_report(
        y_test,
        y_pred,
        labels=kelas,
        target_names=nama_kelas,
        zero_division=0,
        digits=4
    )

    matriks = confusion_matrix(
        y_test,
        y_pred,
        labels=kelas
    )

    df_matriks = pd.DataFrame(
        matriks,
        index=nama_kelas,
        columns=nama_kelas
    )

    df_matriks.index.name = "Aktual"
    df_matriks.columns.name = "Prediksi"

    hasil = {
        "Model": nama,
        "Accuracy": float(accuracy),
        "Precision Macro": float(precision),
        "Recall Macro": float(recall),
        "F1 Macro": float(f1),
        "F1 Weighted": float(f1_weighted)
    }

    return hasil, laporan, df_matriks, y_pred


# ==================================================
# 5. MENYIMPAN HASIL EVALUASI
# ==================================================

def simpan_hasil(nama, laporan, matriks):

    path_laporan = (
        FOLDER_HASIL / f"classification_report_{nama}.txt"
    )

    path_matriks = (
        FOLDER_HASIL / f"confusion_matrix_{nama}.csv"
    )

    path_laporan.write_text(
        laporan,
        encoding="utf-8"
    )

    matriks.to_csv(
        path_matriks,
        encoding="utf-8-sig"
    )


# ==================================================
# 6. PROGRAM UTAMA
# ==================================================

def main():

    print("=" * 60)
    print("PERBANDINGAN MODEL V1 DAN V2")
    print("=" * 60)

    print("\nMembaca data uji...")

    X_test, y_test = baca_data_uji()

    print("Ukuran X_test:", X_test.shape)
    print("Ukuran y_test:", y_test.shape)

    print("\nMemuat model V1 dan V2...")

    svc_v1 = muat_model(MODEL_V1)
    svc_v2 = muat_model(MODEL_V2)

    # Pastikan urutan kelas kedua model sama.
    if list(svc_v1.model.classes_) != list(
        svc_v2.model.classes_
    ):
        raise ValueError(
            "Kelas model V1 dan V2 berbeda."
        )

    # Pastikan pemetaan label kedua model sama.
    for kelas in svc_v1.model.classes_:
        if svc_v1._nama_label(kelas) != svc_v2._nama_label(kelas):
            raise ValueError(
                "Pemetaan label V1 dan V2 berbeda."
            )

    print("\nMengevaluasi V1...")

    hasil_v1, laporan_v1, matriks_v1, pred_v1 = (
        evaluasi_model(
            "V1", svc_v1, X_test, y_test
        )
    )

    print("Mengevaluasi V2...")

    hasil_v2, laporan_v2, matriks_v2, pred_v2 = (
        evaluasi_model(
            "V2", svc_v2, X_test, y_test
        )
    )

    # ----------------------------------------------
    # Tabel perbandingan
    # ----------------------------------------------

    df_hasil = pd.DataFrame([
        hasil_v1,
        hasil_v2
    ])

    print("\n" + "=" * 60)
    print("HASIL PERBANDINGAN V1 DAN V2")
    print("=" * 60)

    print(
        df_hasil.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ----------------------------------------------
    # Selisih performa
    # ----------------------------------------------

    selisih = (
        hasil_v2["F1 Macro"]
        - hasil_v1["F1 Macro"]
    )

    print("\nSelisih F1 Macro (V2 - V1):")
    print(f"{selisih:+.4f}")

    if selisih > 0:
        print("F1 Macro V2 lebih tinggi.")
    elif selisih < 0:
        print("F1 Macro V1 lebih tinggi.")
    else:
        print("F1 Macro kedua model sama.")

    # ----------------------------------------------
    # Classification report
    # ----------------------------------------------

    print("\nCLASSIFICATION REPORT V1")
    print(laporan_v1)

    print("\nCLASSIFICATION REPORT V2")
    print(laporan_v2)

    print("\nCONFUSION MATRIX V1")
    print(matriks_v1)

    print("\nCONFUSION MATRIX V2")
    print(matriks_v2)

    # ----------------------------------------------
    # Simpan hasil
    # ----------------------------------------------

    FOLDER_HASIL.mkdir(
        parents=True,
        exist_ok=True
    )

    df_hasil.to_csv(
        FOLDER_HASIL / "perbandingan_v1_v2.csv",
        index=False,
        encoding="utf-8-sig"
    )

    simpan_hasil("v1", laporan_v1, matriks_v1)
    simpan_hasil("v2", laporan_v2, matriks_v2)

    # Simpan prediksi tiap data untuk pemeriksaan.
    df_prediksi = pd.DataFrame({
        "label_aktual": y_test,
        "prediksi_v1": pred_v1,
        "prediksi_v2": pred_v2,
        "v1_benar": pred_v1 == y_test,
        "v2_benar": pred_v2 == y_test
    })

    df_prediksi.to_csv(
        FOLDER_HASIL / "prediksi_uji_v1_v2.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("EVALUASI BERHASIL")
    print("=" * 60)
    print("Hasil disimpan di:", FOLDER_HASIL)
    print("SELESAI")


if __name__ == "__main__":

    try:
        main()

    except (FileNotFoundError, ValueError) as e:

        print("\n" + "=" * 60)
        print("EVALUASI DIHENTIKAN")
        print("=" * 60)
        print(e)

        raise SystemExit(1)
    
    
   