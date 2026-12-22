# -*- coding: utf-8 -*-
"""
UAS - PIPELINE ONLINE
Analisis Sentimen Ulasan Edlink

Fungsi:
- Memuat model V2
- Validasi input
- Preprocessing
- Ekstraksi fitur TF-IDF
- Prediksi sentimen
- Pencatatan log
- Penyimpanan umpan balik
"""

import csv
import json
import time
import uuid

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nlp_utils import anonymize, preprocess


# ==================================================
# 1. KONFIGURASI
# ==================================================

BASE = Path(__file__).resolve().parent

LOG_COLUMNS = [
    "id",
    "waktu",
    "versi_model",
    "input_anonim",
    "teks_bersih",
    "status",
    "prediksi",
    "keyakinan",
    "waktu_respons_ms",
    "umpan_balik",
    "koreksi_label",
    "catatan"
]

MAX_CHARS = 2000

LABEL_VALID = [
    "negatif",
    "netral",
    "positif"
]


class SentimentService:

    def __init__(
        self,
        model_dir="models/v2",
        log_path="logs/log_demo.csv"
    ):

        # ==========================================
        # 2. MEMUAT MODEL V2
        # ==========================================

        d = BASE / model_dir

        config_path = d / "config.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"Konfigurasi model tidak ditemukan: {config_path}"
            )

        self.cfg = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        self.versi = self.cfg.get(
            "versi_model",
            d.name
        )

        self.pre = self.cfg.get(
            "preprocessing"
        ) or {}

        # ==========================================
        # 3. MEMUAT TF-IDF VECTORIZER
        # ==========================================

        self.vec = self._load_artifact(
            d,
            [
                "tfidf_vectorizer.pkl",
                "tfidf.joblib",
                "tfidf_vectorizer.joblib",
                "vectorizer.pkl"
            ]
        )

        # ==========================================
        # 4. MEMUAT MODEL KLASIFIKASI
        # ==========================================

        self.model = self._load_artifact(
            d,
            [
                "model_terbaik.pkl",
                "model.joblib",
                "model_terbaik.joblib"
            ]
        )

        # Memastikan jumlah fitur sesuai
        if hasattr(self.model, "n_features_in_"):

            jumlah_fitur_model = (
                self.model.n_features_in_
            )

            jumlah_fitur_vectorizer = len(
                self.vec.get_feature_names_out()
            )

            if (
                jumlah_fitur_model
                != jumlah_fitur_vectorizer
            ):
                raise ValueError(
                    "Jumlah fitur model dan TF-IDF "
                    "tidak sesuai. Gunakan pasangan "
                    "model dan vectorizer dari "
                    "pelatihan yang sama."
                )

        # ==========================================
        # 5. MEMUAT MAPPING LABEL
        # ==========================================

        label_path = d / "label_map.json"

        if label_path.exists():

            label_data = json.loads(
                label_path.read_text(
                    encoding="utf-8"
                )
            )

            self.id2label = {
                int(k): str(v).lower()
                for k, v in
                label_data["id2label"].items()
            }

        else:

            classes = list(self.model.classes_)

            if all(
                isinstance(c, str)
                and c.lower() in LABEL_VALID
                for c in classes
            ):

                self.id2label = {}

            else:

                mapping = self.cfg.get(
                    "id2label"
                )

                if not mapping:
                    raise ValueError(
                        "Mapping label tidak ditemukan. "
                        "Sediakan label_map.json atau "
                        "id2label dalam config.json "
                        "sesuai pelatihan model V2."
                    )

                self.id2label = {
                    int(k): str(v).lower()
                    for k, v in mapping.items()
                }

        # Validasi mapping seluruh kelas
        for c in self.model.classes_:
            nama = self._nama_label(c)

            if nama not in LABEL_VALID:
                raise ValueError(
                    f"Label model tidak valid: {nama}"
                )

        self.cfg.setdefault(
            "model_terbaik",
            type(self.model).__name__
        )

        # ==========================================
        # 6. KONFIGURASI LOG
        # ==========================================

        self.log_path = BASE / log_path

        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # ==========================================
        # 7. JENIS SKOR MODEL
        # ==========================================

        if hasattr(self.model, "predict_proba"):

            self.jenis_skor = "probabilitas"

        elif hasattr(
            self.model,
            "decision_function"
        ):

            self.jenis_skor = (
                "skor relatif "
                "(softmax dari decision function)"
            )

        else:

            self.jenis_skor = "tidak tersedia"

    # ==================================================
    # 8. MEMUAT ARTIFACT
    # ==================================================

    @staticmethod
    def _load_artifact(folder, names):

        for name in names:

            path = folder / name

            if path.is_file():
                return joblib.load(path)

        raise FileNotFoundError(
            f"Artifact tidak ditemukan di {folder}. "
            f"Nama file yang diperiksa: "
            f"{', '.join(names)}"
        )

    # ==================================================
    # 9. PREPROCESSING
    # ==================================================

    def _tokens(self, text):

        # Gunakan preprocessing yang sesuai
        # dengan konfigurasi pelatihan model.
        return preprocess(
            anonymize(text),
            negation_join=self.pre.get(
                "negation_join",
                True
            )
        )

    # ==================================================
    # 10. MENGHITUNG SKOR
    # ==================================================

    def _scores(self, X):

        if hasattr(
            self.model,
            "predict_proba"
        ):

            return self.model.predict_proba(X)[0]

        if not hasattr(
            self.model,
            "decision_function"
        ):

            return None

        d = np.asarray(
            self.model.decision_function(X)
        )[0]

        # Penanganan model dua kelas
        if np.ndim(d) == 0:

            d = np.array([
                -float(d),
                float(d)
            ])

        # Softmax stabil secara numerik
        e = np.exp(
            d - np.max(d)
        )

        return e / e.sum()

    def _nama_label(self, class_value):

        if isinstance(class_value, str):
            return class_value.lower()

        return self.id2label[
            int(class_value)
        ]

    # ==================================================
    # 11. VALIDASI INPUT
    # ==================================================

    def validasi(self, text):

        if not isinstance(text, str):

            return (
                False,
                "invalid",
                "Input harus berupa teks."
            )

        if not text.strip():

            return (
                False,
                "invalid",
                "Teks kosong. Masukkan ulasan terlebih dahulu."
            )

        if len(text) > MAX_CHARS:

            return (
                False,
                "invalid",
                f"Teks terlalu panjang "
                f"({len(text)} karakter). "
                f"Maksimal {MAX_CHARS} karakter."
            )

        if not self._tokens(text):

            return (
                False,
                "invalid",
                "Teks tidak memuat kata yang dapat "
                "diproses. Hindari input yang hanya "
                "berisi simbol, angka, atau emoji."
            )

        return True, "ok", ""

    # ==================================================
    # 12. PREDIKSI SENTIMEN
    # ==================================================

    def prediksi(self, text, catat=True):

        t0 = time.perf_counter()

        ok, status, pesan = self.validasi(text)

        hasil = {
            "id": uuid.uuid4().hex[:10],
            "versi_model": self.versi,
            "status": status,
            "pesan": pesan,
            "label": None,
            "skor": {},
            "token": [],
            "jenis_skor": self.jenis_skor
        }

        if ok:

            tokens = self._tokens(text)

            hasil["token"] = tokens

            # Transformasi menggunakan vectorizer
            # yang sudah dilatih pada tahap offline.
            # Tidak melakukan fit ulang.
            X = self.vec.transform(
                [" ".join(tokens)]
            )

            if X.nnz == 0:

                hasil["status"] = (
                    "tidak_dikenali"
                )

                hasil["pesan"] = (
                    "Tidak ada kata yang dikenali "
                    "model. Coba tulis ulasan "
                    "lebih lengkap."
                )

            else:

                # Menghitung skor setiap kelas
                s = self._scores(X)

                classes = self.model.classes_

                if s is not None:

                    hasil["skor"] = {
                        self._nama_label(classes[i]):
                        float(s[i])
                        for i in range(len(s))
                    }

                # Prediksi menggunakan model V2
                pred = self.model.predict(X)[0]

                hasil["label"] = (
                    self._nama_label(pred)
                )

        hasil["waktu_respons_ms"] = round(
            (
                time.perf_counter() - t0
            ) * 1000,
            3
        )

        if catat:
            self._catat(hasil, text)

        return hasil

    # ==================================================
    # 13. LOG PREDIKSI
    # ==================================================

    def _catat(self, h, text):

        baru = (
            not self.log_path.exists()
            or self.log_path.stat().st_size == 0
        )

        with open(
            self.log_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            w = csv.writer(f)

            if baru:
                w.writerow(LOG_COLUMNS)

            teks = (
                anonymize(text)[:300]
                if isinstance(text, str)
                else ""
            )

            w.writerow([
                h["id"],
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                self.versi,
                teks,
                " ".join(h["token"]),
                h["status"],
                h["label"] or "",
                (
                    round(
                        max(h["skor"].values()),
                        4
                    )
                    if h["skor"]
                    else ""
                ),
                h["waktu_respons_ms"],
                "",
                "",
                ""
            ])

    # ==================================================
    # 14. UMPAN BALIK PENGGUNA
    # ==================================================

    def umpan_balik(
        self,
        req_id,
        benar,
        koreksi="",
        catatan=""
    ):

        if not benar and koreksi not in LABEL_VALID:
            raise ValueError(
                "Label koreksi tidak valid."
            )

        if not self.log_path.exists():

            raise FileNotFoundError(
                "File log belum tersedia."
            )

        df = pd.read_csv(
            self.log_path,
            dtype=str
        ).fillna("")

        m = df["id"] == req_id

        if not m.any():

            raise KeyError(
                f"ID {req_id} tidak ada di log."
            )

        df.loc[m, "umpan_balik"] = (
            "benar" if benar else "salah"
        )

        df.loc[m, "koreksi_label"] = (
            "" if benar else koreksi
        )

        df.loc[m, "catatan"] = catatan

        df.to_csv(
            self.log_path,
            index=False,
            encoding="utf-8"
        )