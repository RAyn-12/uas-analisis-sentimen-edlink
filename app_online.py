# -*- coding: utf-8 -*-
"""
UAS - APLIKASI ONLINE
Analisis Sentimen Ulasan Edlink
Model V1 dan V2

Fitur:
- Pilih model V1 / V2 dari sidebar
- Contoh ulasan positif, negatif, netral, dan negasi
- Analisis sentimen
- Skor relatif setiap kelas
- Hasil preprocessing
- Umpan balik sesuai atau tidak sesuai
- Koreksi label positif, negatif, dan netral
- Statistik berdasarkan log CSV dalam bentuk tabel
- Perbandingan hasil prediksi V1 dan V2
- Riwayat prediksi

Jalankan:
python -m streamlit run app_online.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from service import SentimentService


# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="Sentimen Ulasan Edlink",
    page_icon="💬",
    layout="centered"
)


# ==================================================
# 2. CSS
# ==================================================

st.markdown("""
<style>
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    .block-container {
        max-width: 800px;
        padding-top: 2rem;
    }

    div.stButton > button[kind="primary"] {
        background-color: #2563eb;
        border-color: #2563eb;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #1d4ed8;
        border-color: #1d4ed8;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. KONFIGURASI MODEL DAN LOG
# ==================================================

BASE = Path(__file__).resolve().parent

MODEL_DIR = {
    "v1": BASE / "models" / "v1",
    "v2": BASE / "models" / "v2"
}

LOG_PATH = BASE / "logs" / "log_demo.csv"

LABEL_UI = {
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif"
}

DAFTAR_LABEL = [
    "negatif",
    "netral",
    "positif"
]


# ==================================================
# 4. CONTOH ULASAN
# ==================================================

CONTOH = {
    "Contoh positif": (
        "Aplikasinya sangat membantu, "
        "absen dan kuis jadi lebih mudah"
    ),

    "Contoh negatif": (
        "Gabisa login dari kemarin, "
        "notif juga telat terus, "
        "tolong diperbaiki min"
    ),

    "Contoh netral": (
        "Saya menggunakan aplikasi Edlink "
        "untuk melihat jadwal kuliah "
        "dan mengumpulkan tugas."
    ),

    "Contoh negasi": (
        "Tidak buruk sih, "
        "lumayan membantu buat kuliah"
    ),

    "Contoh positif 2": (
        "Tampilan Edlink mudah digunakan "
        "dan pengumpulan tugas berjalan lancar."
    ),

    "Contoh negatif 2": (
        "Aplikasi sering error saat membuka materi "
        "dan gagal mengunggah tugas."
    ),

    "Contoh netral 2": (
        "Dosen mengunggah materi perkuliahan "
        "melalui aplikasi Edlink."
    ),

    "Contoh campuran": (
        "Tampilannya bagus, tetapi aplikasi "
        "sering lambat saat mengunggah tugas."
    )
}


# ==================================================
# 5. SESSION STATE
# ==================================================

if "teks" not in st.session_state:
    st.session_state["teks"] = ""

if "hasil" not in st.session_state:
    st.session_state["hasil"] = None

if "umpan_terkirim" not in st.session_state:
    st.session_state["umpan_terkirim"] = False

if "teks_analisis" not in st.session_state:
    st.session_state["teks_analisis"] = ""

if "versi_analisis" not in st.session_state:
    st.session_state["versi_analisis"] = ""


# ==================================================
# 6. FUNGSI BANTUAN
# ==================================================

def reset_hasil():
    """Menghapus hasil analisis dari tampilan."""

    st.session_state["hasil"] = None
    st.session_state["teks_analisis"] = ""
    st.session_state["versi_analisis"] = ""
    st.session_state["umpan_terkirim"] = False


def isi_contoh(teks_contoh):
    """Mengisi kolom input dengan contoh ulasan."""

    st.session_state["teks"] = teks_contoh
    reset_hasil()


def reset_input():
    """Membersihkan input dan hasil analisis."""

    st.session_state["teks"] = ""
    reset_hasil()


def ganti_model():
    """
    Membersihkan hasil prediksi lama saat model diganti.
    Teks ulasan tetap dipertahankan.
    """

    reset_hasil()


# ==================================================
# 7. MEMUAT MODEL V1 / V2
# ==================================================

@st.cache_resource
def muat_layanan(versi):
    """
    Memuat model sesuai pilihan pengguna.
    Masing-masing versi disimpan dalam cache terpisah.
    """

    return SentimentService(
        model_dir=str(MODEL_DIR[versi]),
        log_path=str(LOG_PATH)
    )


# ==================================================
# 8. MEMBACA LOG CSV
# ==================================================

def baca_log():
    """Membaca riwayat prediksi dari file log."""

    if not LOG_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            LOG_PATH,
            dtype=str
        ).fillna("")

    except pd.errors.EmptyDataError:
        return pd.DataFrame()

    except Exception as e:
        st.warning(f"Log belum dapat dibaca: {e}")
        return pd.DataFrame()


def ambil_log_versi(lg, versi):
    """Mengambil log berdasarkan versi model."""

    if lg.empty:
        return lg.copy()

    if "versi_model" not in lg.columns:
        return pd.DataFrame(columns=lg.columns)

    return lg[
        lg["versi_model"]
        .str.strip()
        .str.lower()
        .eq(versi.lower())
    ].copy()


def hitung_umpan_balik(lg):
    """Menghitung jumlah log yang memiliki umpan balik."""

    if lg.empty or "umpan_balik" not in lg.columns:
        return 0

    return int(
        lg["umpan_balik"]
        .str.strip()
        .ne("")
        .sum()
    )


def buat_statistik(lg):
    """
    Menghitung jumlah prediksi per kelas.
    Hanya status ok yang dihitung jika kolom status tersedia.
    """

    jumlah = {
        "Negatif": 0,
        "Netral": 0,
        "Positif": 0
    }

    if lg.empty:
        return jumlah

    data = lg.copy()

    if "status" in data.columns:
        data = data[
            data["status"]
            .str.strip()
            .str.lower()
            .eq("ok")
        ]

    if "prediksi" not in data.columns:
        return jumlah

    label = (
        data["prediksi"]
        .str.strip()
        .str.lower()
    )

    for nama in DAFTAR_LABEL:
        jumlah[LABEL_UI[nama]] = int(
            label.eq(nama).sum()
        )

    return jumlah


# ==================================================
# 9. SIDEBAR PILIH MODEL
# ==================================================

with st.sidebar:

    st.header("Pengaturan Model")

    versi_model = st.radio(
        "Pilih versi model",
        options=["v1", "v2"],
        format_func=lambda x: x.upper(),
        key="pilihan_model",
        on_change=ganti_model
    )

    st.info(
        f"Model aktif: {versi_model.upper()}"
    )

    if versi_model == "v1":
        st.caption(
            "Model awal hasil pelatihan."
        )

    else:
        st.caption(
            "Model hasil pelatihan ulang "
            "dengan umpan balik pengguna."
        )


# ==================================================
# 10. MEMUAT MODEL AKTIF
# ==================================================

try:

    svc = muat_layanan(versi_model)

except Exception as e:

    st.error(
        f"Model analisis sentimen "
        f"{versi_model.upper()} gagal dimuat."
    )

    st.write(
        f"Periksa folder models/{versi_model}, "
        "config.json, model klasifikasi, "
        "TF-IDF vectorizer, dan mapping label."
    )

    with st.expander("Detail error"):
        st.exception(e)

    st.stop()


# ==================================================
# 11. STATISTIK LOG MODEL AKTIF
# ==================================================

def tampilkan_log():

    lg = baca_log()

    lg_aktif = ambil_log_versi(
        lg,
        versi_model
    )

    jumlah_permintaan = len(lg_aktif)

    jumlah_umpan_balik = hitung_umpan_balik(
        lg_aktif
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Permintaan",
        jumlah_permintaan
    )

    col2.metric(
        "Umpan balik",
        jumlah_umpan_balik
    )


# ==================================================
# 12. SIDEBAR INFORMASI MODEL
# ==================================================

with st.sidebar:

    st.divider()

    st.header("Info Model")

    st.write("**Model yang digunakan**")

    st.write(
        svc.cfg.get(
            "model_terbaik",
            type(svc.model).__name__
        )
    )

    st.write("**Versi model**")

    st.write(
        str(svc.versi).upper()
    )

    st.write("**Jenis skor**")

    st.caption(
        svc.jenis_skor
    )

    st.divider()

    st.subheader(
        f"Statistik {versi_model.upper()}"
    )

    tampilkan_log()

    st.divider()

    st.caption(
        "Input dicatat menggunakan "
        "fungsi anonimisasi."
    )


# ==================================================
# 13. HALAMAN UTAMA
# ==================================================

st.title("Analisis Sentimen Ulasan Edlink")

st.write(
    "Aplikasi ini digunakan untuk mengelompokkan "
    "ulasan pengguna aplikasi Edlink ke dalam "
    "tiga kategori, yaitu negatif, netral, dan positif."
)

st.caption(
    f"Versi model aktif: {versi_model.upper()}"
)

st.divider()


# ==================================================
# 14. PILIH CONTOH INPUT
# ==================================================

st.subheader("Contoh Ulasan")

st.write(
    "Pilih contoh ulasan untuk mengisi "
    "kolom input secara otomatis."
)

nama_contoh = st.selectbox(
    "Pilih contoh ulasan",
    options=list(CONTOH.keys())
)

st.caption(
    CONTOH[nama_contoh]
)

st.button(
    "Gunakan Contoh Ulasan",
    use_container_width=True,
    on_click=isi_contoh,
    args=(CONTOH[nama_contoh],)
)

st.divider()


# ==================================================
# 15. INPUT ULASAN
# ==================================================

st.subheader("Input Ulasan")

teks = st.text_area(
    "Masukkan teks ulasan",
    key="teks",
    height=150,
    placeholder=(
        "Contoh: aplikasi Edlink sering error "
        "saat saya ingin mengumpulkan tugas."
    ),
    on_change=reset_hasil
)

kolom_analisis, kolom_reset = st.columns(
    [3, 1]
)

with kolom_analisis:

    tombol_analisis = st.button(
        "Analisis Sentimen",
        type="primary",
        use_container_width=True
    )

with kolom_reset:

    st.button(
        "Reset",
        use_container_width=True,
        on_click=reset_input
    )


# ==================================================
# 16. PROSES PREDIKSI
# ==================================================

if tombol_analisis:

    reset_hasil()

    if not teks.strip():

        st.warning(
            "Masukkan teks ulasan terlebih dahulu."
        )

    else:

        try:

            with st.spinner(
                f"Sedang menganalisis ulasan "
                f"menggunakan {versi_model.upper()}..."
            ):

                hasil_prediksi = svc.prediksi(
                    teks.strip()
                )

            st.session_state["hasil"] = (
                hasil_prediksi
            )

            st.session_state["teks_analisis"] = (
                teks.strip()
            )

            st.session_state["versi_analisis"] = (
                versi_model
            )

        except Exception as e:

            st.error(
                "Terjadi kesalahan saat "
                "melakukan prediksi."
            )

            with st.expander(
                "Detail error prediksi"
            ):

                st.exception(e)


# ==================================================
# 17. TAMPILKAN HASIL PREDIKSI
# ==================================================

h = st.session_state.get("hasil")

hasil_valid = (
    h is not None
    and st.session_state["versi_analisis"]
    == versi_model
    and st.session_state["teks_analisis"]
    == teks.strip()
)

if hasil_valid:

    status = h.get("status", "")

    if status == "invalid":

        st.warning(
            h.get(
                "pesan",
                "Input ulasan tidak valid."
            )
        )

    elif status == "tidak_dikenali":

        st.info(
            h.get(
                "pesan",
                "Teks tidak dapat dikenali model."
            )
        )

    elif status == "ok":

        st.divider()

        st.subheader("Hasil Analisis")

        label = str(
            h.get("label", "")
        ).strip().lower()

        label_tampil = LABEL_UI.get(
            label,
            label
        )

        with st.container(border=True):

            st.write(
                "**Prediksi sentimen:**"
            )

            if label == "negatif":

                st.error(
                    f"🔴 {label_tampil}"
                )

            elif label == "netral":

                st.warning(
                    f"🟡 {label_tampil}"
                )

            elif label == "positif":

                st.success(
                    f"🟢 {label_tampil}"
                )

            else:

                st.info(
                    f"Label prediksi: {label}"
                )

            st.write(
                "**Model:**",
                svc.cfg.get(
                    "model_terbaik",
                    type(svc.model).__name__
                )
            )

            st.write(
                "**Versi model:**",
                str(
                    h.get(
                        "versi_model",
                        versi_model
                    )
                ).upper()
            )

            # Waktu respons
            if "waktu_respons_ms" in h:

                st.metric(
                    "Waktu respons",
                    f"{h['waktu_respons_ms']} ms"
                )

            # Skor relatif setiap kelas
            # Ditampilkan dalam bentuk tabel, bukan diagram.
            skor_data = h.get("skor")

            if isinstance(skor_data, dict) and skor_data:

                st.write(
                    "**Skor relatif setiap kelas**"
                )

                try:

                    df_skor = pd.DataFrame({
                        "Sentimen": list(skor_data.keys()),
                        "Skor relatif": list(skor_data.values())
                    })

                    df_skor["Sentimen"] = (
                        df_skor["Sentimen"]
                        .astype(str)
                        .str.capitalize()
                    )

                    df_skor["Skor relatif"] = pd.to_numeric(
                        df_skor["Skor relatif"],
                        errors="coerce"
                    )

                    st.dataframe(
                        df_skor,
                        use_container_width=True,
                        hide_index=True
                    )

                except (ValueError, TypeError):

                    st.caption(
                        "Skor relatif tidak dapat "
                        "ditampilkan."
                    )

                st.caption(
                    "Skor relatif bukan probabilitas "
                    "keyakinan yang terkalibrasi."
                )

            # Hasil preprocessing
            token = h.get("token", [])

            with st.expander(
                "Lihat hasil preprocessing"
            ):

                if isinstance(
                    token,
                    (list, tuple)
                ) and token:

                    st.code(
                        " ".join(
                            str(t) for t in token
                        ),
                        language="text"
                    )

                elif token:

                    st.code(
                        str(token),
                        language="text"
                    )

                else:

                    st.caption(
                        "Hasil tokenisasi "
                        "tidak tersedia."
                    )

    else:

        st.warning(
            f"Status hasil prediksi "
            f"tidak dikenali: {status}"
        )


    # ==================================================
    # 18. UMPAN BALIK PENGGUNA
    # ==================================================

    if status in ("ok", "tidak_dikenali"):

        st.divider()

        st.subheader("Umpan Balik")

        if st.session_state.get("umpan_terkirim"):

            st.success(
                "Terima kasih, umpan balik tersimpan."
            )

        else:

            sesuai = st.radio(
                "Apakah hasil prediksi sudah sesuai?",
                options=[
                    "Sesuai",
                    "Tidak sesuai"
                ],
                horizontal=True,
                key=f"sesuai_{h.get('id')}"
            )

            koreksi = ""
            catatan = ""

            # Pilihan koreksi hanya muncul jika
            # hasil prediksi dinilai tidak sesuai.
            if sesuai == "Tidak sesuai":

                koreksi = st.radio(
                    "Pilih sentimen yang benar:",
                    options=[
                        "positif",
                        "negatif",
                        "netral"
                    ],
                    format_func=lambda x: x.capitalize(),
                    horizontal=True,
                    key=f"koreksi_{h.get('id')}"
                )

                catatan = st.text_input(
                    "Catatan tambahan (opsional)",
                    placeholder=(
                        "Masukkan alasan koreksi "
                        "jika diperlukan..."
                    ),
                    key=f"catatan_{h.get('id')}"
                )

            if st.button(
                "Simpan Umpan Balik",
                use_container_width=True,
                key=f"simpan_{h.get('id')}"
            ):

                try:

                    svc.umpan_balik(
                        h["id"],
                        sesuai == "Sesuai",
                        koreksi,
                        catatan
                    )

                    st.session_state[
                        "umpan_terkirim"
                    ] = True

                    st.rerun()

                except Exception as e:

                    st.error(
                        "Umpan balik gagal disimpan."
                    )

                    with st.expander(
                        "Detail error umpan balik"
                    ):

                        st.exception(e)


# ==================================================
# 19. STATISTIK HASIL PREDIKSI
# ==================================================

st.divider()

st.subheader("Statistik Hasil Prediksi")

st.write(
    "Statistik jumlah prediksi sentimen "
    "berdasarkan riwayat log aplikasi."
)

lg = baca_log()

lg_v1 = ambil_log_versi(
    lg,
    "v1"
)

lg_v2 = ambil_log_versi(
    lg,
    "v2"
)

statistik_v1 = buat_statistik(
    lg_v1
)

statistik_v2 = buat_statistik(
    lg_v2
)

pilihan_statistik = st.radio(
    "Tampilkan statistik",
    [
        "Model Aktif",
        "Perbandingan V1 dan V2"
    ],
    horizontal=True,
    key="pilihan_statistik"
)


# ==================================================
# 20. STATISTIK MODEL AKTIF
# ==================================================

if pilihan_statistik == "Model Aktif":

    if versi_model == "v1":
        statistik_aktif = statistik_v1
    else:
        statistik_aktif = statistik_v2

    st.markdown(
        f"### Statistik Model {versi_model.upper()}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🔴 Negatif",
        statistik_aktif["Negatif"]
    )

    col2.metric(
        "🟡 Netral",
        statistik_aktif["Netral"]
    )

    col3.metric(
        "🟢 Positif",
        statistik_aktif["Positif"]
    )

    total = sum(
        statistik_aktif.values()
    )

    st.metric(
        "Total Prediksi Valid",
        total
    )

    df_statistik = pd.DataFrame({
        "Sentimen": [
            "Negatif",
            "Netral",
            "Positif"
        ],

        "Jumlah": [
            statistik_aktif["Negatif"],
            statistik_aktif["Netral"],
            statistik_aktif["Positif"]
        ]
    })

    if total == 0:

        st.info(
            "Belum ada hasil prediksi valid "
            "yang tercatat untuk model ini. "
            "Lakukan analisis sentimen terlebih dahulu."
        )

    with st.expander(
        "Lihat tabel statistik"
    ):

        st.dataframe(
            df_statistik,
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# 21. PERBANDINGAN V1 DAN V2
# ==================================================

else:

    st.markdown(
        "### Perbandingan Model V1 dan V2"
    )

    total_v1 = sum(
        statistik_v1.values()
    )

    total_v2 = sum(
        statistik_v2.values()
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Prediksi V1",
        total_v1
    )

    col2.metric(
        "Total Prediksi V2",
        total_v2
    )

    df_perbandingan = pd.DataFrame({
        "Sentimen": [
            "Negatif",
            "Netral",
            "Positif"
        ],

        "V1": [
            statistik_v1["Negatif"],
            statistik_v1["Netral"],
            statistik_v1["Positif"]
        ],

        "V2": [
            statistik_v2["Negatif"],
            statistik_v2["Netral"],
            statistik_v2["Positif"]
        ]
    })

    if total_v1 + total_v2 == 0:

        st.info(
            "Belum ada riwayat prediksi valid "
            "untuk V1 maupun V2."
        )

    st.markdown(
        "**Tabel Perbandingan Hasil Prediksi**"
    )

    st.dataframe(
        df_perbandingan,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 22. RIWAYAT PREDIKSI
# ==================================================

st.divider()

with st.expander(
    "Lihat riwayat prediksi model aktif"
):

    lg_aktif = ambil_log_versi(
        lg,
        versi_model
    )

    if lg_aktif.empty:

        st.info(
            "Belum ada riwayat prediksi "
            "untuk model ini."
        )

    else:

        kolom_tampil = [
            kolom
            for kolom in [
                "waktu",
                "versi_model",
                "status",
                "prediksi",
                "waktu_respons_ms",
                "umpan_balik",
                "koreksi_label",
                "catatan"
            ]
            if kolom in lg_aktif.columns
        ]

        if kolom_tampil:

            st.dataframe(
                lg_aktif[kolom_tampil]
                .tail(20)
                .iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Kolom riwayat yang diperlukan "
                "tidak tersedia."
            )


# ==================================================
# 23. INFORMASI PERGANTIAN MODEL
# ==================================================

st.divider()

st.caption(
    "Untuk membandingkan hasil V1 dan V2, "
    "gunakan ulasan yang sama, lalu ganti model "
    "melalui sidebar dan jalankan analisis kembali."
)

st.caption(
    "Statistik jumlah prediksi bukan nilai akurasi. "
    "Pengukuran akurasi memerlukan label sebenarnya "
    "sebagai pembanding."
)


# ==================================================
# 24. FOOTER
# ==================================================

st.divider()

st.caption(
    "Aplikasi Analisis Sentimen Ulasan Edlink "
    "— Natural Language Processing"
)