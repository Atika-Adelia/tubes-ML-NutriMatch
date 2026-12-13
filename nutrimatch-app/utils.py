"""Fungsi bantu bersama untuk semua halaman dashboard NutriMatch."""
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ART_DIR = Path(__file__).parent / "artifacts"

# Rentang data latih (dipakai untuk membatasi input agar model tidak mengekstrapolasi).
AGE_RANGE = (18, 63)
HEIGHT_CM_RANGE = (130, 203)
WEIGHT_KG_RANGE = (32.0, 130.0)
BMI_RANGE = (9.52, 70.0)

# Nilai kategori harus persis sama dengan dataset, termasuk ejaan "Obuse".
LEVEL_DISPLAY = {
    "Underweight": "Underweight (kurus)",
    "Normal": "Normal",
    "Overweight": "Overweight",
    "Obuse": "Obesitas",
}
GOAL_DISPLAY = {"Weight Gain": "Menaikkan berat badan", "Weight Loss": "Menurunkan berat badan"}
TYPE_DISPLAY = {"Muscular Fitness": "Muscular Fitness (otot)", "Cardio Fitness": "Cardio Fitness (kardio)"}

DIET_SECTION_LABEL = {
    "Vegetables": "🥦 Sayuran",
    "Protein Intake": "🍗 Asupan protein",
    "Juice": "🧃 Jus",
}


def bmi_to_level(bmi: float) -> str:
    """Kategori BMI sesuai batas yang terlihat pada dataset (18,5 / 24,9 / 29,9)."""
    if bmi < 18.5:
        return "Underweight"
    if bmi <= 24.9:
        return "Normal"
    if bmi <= 29.9:
        return "Overweight"
    return "Obuse"


def level_to_goal(level: str) -> str:
    """Pada dataset, Fitness Goal sepenuhnya ditentukan oleh Level."""
    return "Weight Gain" if level in ("Underweight", "Normal") else "Weight Loss"


def parse_diet(text: str):
    """Pecah teks diet 'Vegetables: (...); Protein Intake: (...); Juice: (...)'."""
    parts = re.findall(
        r"(Vegetables|Protein Intake|Juice)\s*:\s*\((.*?)\)\s*(?:;|$)", text, flags=re.S
    )
    return [(name, re.sub(r"\s+", " ", items).strip()) for name, items in parts]


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return joblib.load(ART_DIR / "nutrimatch_rf.joblib")


@st.cache_data
def load_meta() -> dict:
    return json.loads((ART_DIR / "meta.json").read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ART_DIR / name, index_col=0)


def artifacts_ready() -> bool:
    needed = [
        "nutrimatch_rf.joblib", "meta.json", "metrics_summary.csv",
        "random_split_comparison.csv", "random_forest_classification_report.csv",
        "decision_tree_classification_report.csv", "random_forest_confusion_matrix.csv",
        "decision_tree_confusion_matrix.csv",
    ]
    missing = [n for n in needed if not (ART_DIR / n).exists()]
    if missing:
        st.error(
            "File berikut belum ada di folder `artifacts/`: " + ", ".join(f"`{m}`" for m in missing)
            + ". Jalankan cell ekspor di akhir notebook, lalu salin hasilnya ke folder tersebut."
        )
        st.stop()
    return True


def version_warning(meta: dict) -> None:
    import sklearn

    trained = meta.get("sklearn_version")
    if trained and trained != sklearn.__version__:
        st.warning(
            f"Model dilatih dengan scikit-learn {trained}, sedangkan app memakai {sklearn.__version__}. "
            "Samakan versi di `requirements.txt` agar prediksi tidak error atau bergeser."
        )
