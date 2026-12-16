import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    AGE_RANGE,
    BMI_RANGE,
    GOAL_DISPLAY,
    HEIGHT_CM_RANGE,
    LEVEL_DISPLAY,
    TYPE_DISPLAY,
    WEIGHT_KG_RANGE,
    DIET_SECTION_LABEL,
    artifacts_ready,
    bmi_to_level,
    level_to_goal,
    load_csv,
    load_meta,
    load_model,
    parse_diet,
    version_warning,
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    :root {
        --nm-ink: #294638;
        --nm-muted: #6d8276;
        --nm-green: #6f9f80;
        --nm-green-dark: #47775b;
        --nm-mint: #e8f3eb;
        --nm-glass: rgba(255, 255, 255, 0.58);
        --nm-glass-border: rgba(255, 255, 255, 0.82);
    }

    html, body, [class*="css"], .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMarkdownContainer"] {
        font-family: 'Poppins', sans-serif !important;
    }

    .stApp {
        color: var(--nm-ink);
        background:
            radial-gradient(circle at 8% 8%, rgba(195, 225, 202, 0.75), transparent 32%),
            radial-gradient(circle at 92% 18%, rgba(215, 237, 221, 0.85), transparent 28%),
            linear-gradient(135deg, #f3f8f3 0%, #e9f3eb 48%, #f7faf6 100%);
        background-attachment: fixed;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label, span, div {
        font-family: 'Poppins', sans-serif;
    }

    h1 {
        color: #294f3a !important;
        font-weight: 700 !important;
        letter-spacing: -0.7px;
    }

    h2, h3 {
        color: #315a42 !important;
        font-weight: 600 !important;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--nm-muted) !important;
    }

    /* Glass panels for Streamlit bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--nm-glass) !important;
        border: 1px solid var(--nm-glass-border) !important;
        border-radius: 22px !important;
        box-shadow: 0 10px 30px rgba(65, 105, 78, 0.09) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }

    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-radius: 22px !important;
    }

    /* Compact metric cards: BMI, category, and goal */
    [data-testid="stMetric"] {
        min-height: 94px;
        padding: 0.75rem 0.85rem;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.62);
        border: 1px solid rgba(255, 255, 255, 0.9);
        box-shadow: 0 5px 16px rgba(65, 105, 78, 0.06);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }

    [data-testid="stMetricLabel"] p {
        color: #718679 !important;
        font-size: 0.72rem !important;
        font-weight: 500 !important;
        line-height: 1.25 !important;
    }

    [data-testid="stMetricValue"] {
        color: #315a42 !important;
        font-size: 1.18rem !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.7rem !important;
    }

    /* Inputs */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        border-radius: 12px !important;
        background: rgba(255, 255, 255, 0.72) !important;
    }

    [data-testid="stRadio"] label,
    [data-testid="stNumberInput"] label {
        color: #405d4c !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
    }

    /* Buttons */
    .stButton > button {
        border: 1px solid rgba(93, 145, 108, 0.25) !important;
        border-radius: 13px !important;
        background: linear-gradient(135deg, #79a98a, #5f9272) !important;
        color: #ffffff !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #689b79, #4f805f) !important;
        border-color: rgba(79, 128, 95, 0.5) !important;
        box-shadow: 0 7px 18px rgba(79, 128, 95, 0.18);
        transform: translateY(-1px);
    }

    /* Alerts and dividers */
    [data-testid="stAlert"] {
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.7) !important;
    }

    hr {
        border-color: rgba(91, 132, 101, 0.16) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(225, 240, 228, 0.96), rgba(238, 247, 239, 0.94)) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.8);
    }

    /* Keep small supporting text readable */
    small, .st-emotion-cache-16idsys p {
        color: #718679;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load model and supporting artifacts
# -----------------------------------------------------------------------------
artifacts_ready()
model = load_model()
meta = load_meta()
rf_report = load_csv("random_forest_classification_report.csv")
version_warning(meta)


st.title("🥗 Rekomendasi Diet")
st.caption(
    "Isi data diri untuk mendapatkan prediksi satu dari 10 paket diet "
)

left, right = st.columns([1, 1.25], gap="large")


# Input pengguna
with left:
    with st.container(border=True):
        st.subheader("Data diri")

        sex = st.radio(
            "Jenis kelamin",
            ["Male", "Female"],
            horizontal=True,
            format_func=lambda value: {
                "Male": "Laki-laki",
                "Female": "Perempuan",
            }[value],
        )

        age = st.number_input(
            "Usia (tahun)",
            min_value=AGE_RANGE[0],
            max_value=AGE_RANGE[1],
            value=25,
            step=1,
        )

        c1, c2 = st.columns(2)
        height_cm = c1.number_input(
            "Tinggi (cm)",
            min_value=HEIGHT_CM_RANGE[0],
            max_value=HEIGHT_CM_RANGE[1],
            value=165,
            step=1,
        )
        weight = c2.number_input(
            "Berat (kg)",
            min_value=WEIGHT_KG_RANGE[0],
            max_value=WEIGHT_KG_RANGE[1],
            value=60.0,
            step=0.5,
        )

        yn = lambda value: {"No": "Tidak", "Yes": "Ya"}[value]
        c3, c4 = st.columns(2)
        hypertension = c3.radio(
            "Hipertensi", ["No", "Yes"], horizontal=True, format_func=yn
        )
        diabetes = c4.radio(
            "Diabetes", ["No", "Yes"], horizontal=True, format_func=yn
        )

        fitness_type = st.radio(
            "Tipe kebugaran",
            ["Muscular Fitness", "Cardio Fitness"],
            format_func=lambda value: TYPE_DISPLAY[value],
        )

        # Fitur turunan dihitung otomatis agar konsisten dengan pola dataset.
        bmi = round(weight / (height_cm / 100) ** 2, 2)
        level = bmi_to_level(bmi)
        goal = level_to_goal(level)

        st.divider()
        st.markdown("**Ringkasan kondisi**")
        m1, m2, m3 = st.columns(3, gap="small")
        m1.metric("BMI", f"{bmi:.2f}")
        m2.metric("Kategori", LEVEL_DISPLAY[level])
        m3.metric("Tujuan", GOAL_DISPLAY[goal])

        st.caption(
            "Pada dataset latih, tujuan (Fitness Goal) mengikuti kategori BMI: "
            "Underweight/Normal → naik berat, Overweight/Obesitas → turun berat."
        )

        if not (BMI_RANGE[0] <= bmi <= BMI_RANGE[1]):
            st.warning(
                "BMI berada di luar rentang data latih. Hasil prediksi mungkin "
                "kurang dapat diandalkan."
            )

# Prediksi model
row = pd.DataFrame(
    [
        {
            "Sex": sex,
            "Age": age,
            "Height": height_cm / 100,
            "Weight": weight,
            "Hypertension": hypertension,
            "Diabetes": diabetes,
            "BMI": bmi,
            "Level": level,
            "Fitness Goal": goal,
            "Fitness Type": fitness_type,
        }
    ]
)

proba = model.predict_proba(row)[0]
classes = [f"Diet_{int(class_value) + 1}" for class_value in model.classes_]
order = np.argsort(proba)[::-1]
best_code = classes[order[0]]
best_p = float(proba[order[0]])


# Hasil rekomendasi
with right:
    with st.container(border=True):
        st.subheader(f"Hasil: {best_code.replace('_', ' ')}")
        st.metric("Probabilitas model", f"{best_p * 100:.1f}%")

        sections = parse_diet(meta["classes"][best_code])
        if sections:
            for name, items in sections:
                with st.container(border=True):
                    st.markdown(f"**{DIET_SECTION_LABEL.get(name, name)}**")
                    st.write(items)
        else:
            st.write(meta["classes"][best_code])

        f1 = float(rf_report.loc[best_code, "f1-score"])
        support = int(rf_report.loc[best_code, "support"])

        if f1 < 0.80:
            st.warning(
                f"Kelas ini termasuk yang sulit bagi model: F1 pada data uji "
                f"{f1:.2f} (support {support}). Periksa juga kandidat lain di bawah."
            )
        else:
            st.caption(
                f"F1 kelas ini pada data uji: {f1:.2f} (support {support})."
            )

        st.markdown("**3 kandidat teratas**")
        top = pd.DataFrame(
            {
                "Kelas": [classes[index].replace("_", " ") for index in order[:3]],
                "Probabilitas": [float(proba[index]) for index in order[:3]],
            }
        )

        chart_data = top.iloc[::-1]
        fig = px.bar(
            chart_data,
            x="Probabilitas",
            y="Kelas",
            orientation="h",
            text=chart_data["Probabilitas"].map(
                lambda value: f"{value * 100:.1f}%"
            ),
            color_discrete_sequence=["#79A98A"],
        )
        fig.update_layout(
            xaxis_range=[0, 1],
            height=220,
            margin=dict(l=0, r=35, t=12, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.12)",
            font=dict(family="Poppins, sans-serif", color="#294638", size=12),
            xaxis=dict(
                title=None,
                tickformat=".0%",
                showgrid=True,
                gridcolor="rgba(88, 126, 98, 0.13)",
                zeroline=False,
            ),
            yaxis=dict(title=None, showgrid=False),
            showlegend=False,
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
            textfont=dict(family="Poppins, sans-serif", size=11, color="#315A42"),
        )
        st.plotly_chart(fig, use_container_width=True)


st.info(
    "Ini merupakan keluaran model machine learning untuk keperluan tugas, "
    "bukan saran medis. Skor tinggi hanya berarti model mampu meniru label pada "
    "dataset, bukan bukti bahwa diet tersebut cocok secara klinis. Untuk kondisi "
    "hipertensi atau diabetes, konsultasikan dengan tenaga kesehatan."
)
