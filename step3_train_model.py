from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# 1. KONFIGURASI
# ==================================================

BASE = Path(__file__).resolve().parent

ART = BASE / "artifacts"
MODELS = BASE / "models"
RESULTS = BASE / "results"

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

SEED = 42

LABELS = ["negatif", "netral", "positif"]
LABEL_IDS = [0, 1, 2]

# ==================================================
# 2. MEMBACA DATA HASIL UTS
# ==================================================

print("=" * 60)
print("MEMBACA DATA HASIL UTS")
print("=" * 60)

X_train = sparse.load_npz(ART / "X_train.npz")
X_val = sparse.load_npz(ART / "X_val.npz")
X_test = sparse.load_npz(ART / "X_test.npz")

y_train = np.load(ART / "y_train.npy")
y_val = np.load(ART / "y_val.npy")
y_test = np.load(ART / "y_test.npy")

print("X_train :", X_train.shape)
print("X_val   :", X_val.shape)
print("X_test  :", X_test.shape)

print("y_train :", y_train.shape)
print("y_val   :", y_val.shape)
print("y_test  :", y_test.shape)

# ==================================================
# 3. MENYIAPKAN MODEL
# ==================================================

models = {
    "Mayoritas": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=SEED
    ),

    "Linear SVM": LinearSVC(
        max_iter=10000,
        random_state=SEED
    )
}

# ==================================================
# 4. FUNGSI EVALUASI
# ==================================================

def evaluate(model, X, y, nama, split):
    pred = model.predict(X)

    accuracy = accuracy_score(y, pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y,
            pred,
            labels=LABEL_IDS,
            average="macro",
            zero_division=0
        )
    )

    print(f"\nModel : {nama}")
    print(f"Data  : {split}")
    print(f"Accuracy        : {accuracy:.4f}")
    print(f"Macro Precision : {precision:.4f}")
    print(f"Macro Recall    : {recall:.4f}")
    print(f"Macro F1        : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y,
        pred,
        labels=LABEL_IDS,
        target_names=LABELS,
        zero_division=0
    ))

    # Membuat confusion matrix
    cm = confusion_matrix(
        y, pred, labels=LABEL_IDS
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS
    )

    disp.plot(ax=ax, values_format="d")

    ax.set_title(f"Confusion Matrix\n{nama} - {split}")
    fig.tight_layout()

    filename = nama.lower().replace(" ", "_")

    fig.savefig(
        RESULTS / f"confusion_matrix_{filename}_{split}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Menyimpan laporan per kelas
    report = classification_report(
        y,
        pred,
        labels=LABEL_IDS,
        target_names=LABELS,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS / f"report_{filename}_{split}.csv"
    )

    return {
        "model": nama,
        "split": split,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }

# ==================================================
# 5. PELATIHAN DAN VALIDASI
# ==================================================

validation_results = []

print("\n" + "=" * 60)
print("PELATIHAN DAN VALIDASI MODEL")
print("=" * 60)

for nama, model in models.items():
    print(f"\nMelatih {nama}...")

    model.fit(X_train, y_train)

    hasil = evaluate(
        model,
        X_val,
        y_val,
        nama,
        "val"
    )

    validation_results.append(hasil)

# ==================================================
# 6. MEMILIH MODEL BERDASARKAN VALIDASI
# ==================================================

df_val = pd.DataFrame(validation_results)

df_val.to_csv(
    RESULTS / "hasil_validasi.csv",
    index=False
)

# Mayoritas hanya digunakan sebagai baseline
kandidat = df_val[
    df_val["model"] != "Mayoritas"
]

best_idx = kandidat["macro_f1"].idxmax()
best_name = df_val.loc[best_idx, "model"]

print("\n" + "=" * 60)
print("MODEL TERPILIH BERDASARKAN VALIDASI")
print("=" * 60)

print("Model terbaik:", best_name)

# Simpan pilihan sebelum evaluasi data uji
joblib.dump(
    models[best_name],
    MODELS / "model_terbaik.pkl"
)

config = {
    "model_terbaik": best_name,
    "dasar_pemilihan": "Macro-F1 validasi",
    "seed": SEED,
    "labels": LABELS
}

(MODELS / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

# ==================================================
# 7. EVALUASI AKHIR DATA UJI
# ==================================================

print("\n" + "=" * 60)
print("EVALUASI AKHIR DATA UJI")
print("=" * 60)

test_results = []

for nama, model in models.items():
    hasil = evaluate(
        model,
        X_test,
        y_test,
        nama,
        "test"
    )

    test_results.append(hasil)

    filename = nama.lower().replace(" ", "_")

    joblib.dump(
        model,
        MODELS / f"{filename}.pkl"
    )

# ==================================================
# 8. MENYIMPAN HASIL TABEL EVALUASI
# ==================================================

df_test = pd.DataFrame(test_results)

df_test.to_csv(
    RESULTS / "tabel_3_evaluasi.csv",
    index=False
)

print("\n" + "=" * 60)
print("HASIL EVALUASI DATA UJI")
print("=" * 60)

print(df_test.round(4).to_string(index=False))

print("\nModel terpilih:", best_name)
print("Model tersimpan di:", MODELS)
print("Hasil tersimpan di:", RESULTS)

print("\nSELESAI")