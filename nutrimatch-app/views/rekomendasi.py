import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    AGE_RANGE, BMI_RANGE, GOAL_DISPLAY, HEIGHT_CM_RANGE, LEVEL_DISPLAY, TYPE_DISPLAY,
    WEIGHT_KG_RANGE, DIET_SECTION_LABEL, artifacts_ready, bmi_to_level, level_to_goal,
    load_csv, load_meta, load_model, parse_diet, version_warning,
)

artifacts_ready()
model = load_model()
meta = load_meta()
rf_report = load_csv("random_forest_classification_report.csv")
version_warning(meta)

st.title("🥗 Rekomendasi Diet")
st.caption("Isi data diri, lalu model Random Forest memilih 1 dari 10 paket diet yang paling sesuai.")

left, right = st.columns([1, 1.25], gap="large")

# ---------------------------------------------------------------- input
with left:
    st.subheader("Data diri")
    sex = st.radio(
        "Jenis kelamin", ["Male", "Female"], horizontal=True,
        format_func=lambda v: {"Male": "Laki-laki", "Female": "Perempuan"}[v],
    )
    age = st.number_input(
        "Usia (tahun)", min_value=AGE_RANGE[0], max_value=AGE_RANGE[1], value=25, step=1
    )
    c1, c2 = st.columns(2)
    height_cm = c1.number_input(
        "Tinggi (cm)", min_value=HEIGHT_CM_RANGE[0], max_value=HEIGHT_CM_RANGE[1], value=165, step=1
    )
    weight = c2.number_input(
        "Berat (kg)", min_value=WEIGHT_KG_RANGE[0], max_value=WEIGHT_KG_RANGE[1], value=60.0, step=0.5
    )
    yn = lambda v: {"No": "Tidak", "Yes": "Ya"}[v]
    c3, c4 = st.columns(2)
    hypertension = c3.radio("Hipertensi", ["No", "Yes"], horizontal=True, format_func=yn)
    diabetes = c4.radio("Diabetes", ["No", "Yes"], horizontal=True, format_func=yn)
    fitness_type = st.radio(
        "Tipe kebugaran", ["Muscular Fitness", "Cardio Fitness"],
        format_func=lambda v: TYPE_DISPLAY[v],
    )

    # Fitur turunan: dihitung otomatis agar konsisten dengan pola dataset.
    bmi = round(weight / (height_cm / 100) ** 2, 2)
    level = bmi_to_level(bmi)
    goal = level_to_goal(level)

    st.divider()
    st.markdown("**Dihitung otomatis**")
    m1, m2, m3 = st.columns(3)
    m1.metric("BMI", f"{bmi:.2f}")
    m2.metric("Kategori", LEVEL_DISPLAY[level])
    m3.metric("Tujuan", GOAL_DISPLAY[goal])
    st.caption(
        "Pada dataset latih, tujuan (Fitness Goal) selalu mengikuti kategori BMI: "
        "Underweight/Normal → naik berat, Overweight/Obesitas → turun berat."
    )
    if not (BMI_RANGE[0] <= bmi <= BMI_RANGE[1]):
        st.warning("BMI berada di luar rentang data latih, hasil prediksi kurang bisa diandalkan.")

# ---------------------------------------------------------------- prediksi
row = pd.DataFrame([{
    "Sex": sex, "Age": age, "Height": height_cm / 100, "Weight": weight,
    "Hypertension": hypertension, "Diabetes": diabetes, "BMI": bmi,
    "Level": level, "Fitness Goal": goal, "Fitness Type": fitness_type,
}])
proba = model.predict_proba(row)[0]
classes = [f"Diet_{int(c) + 1}" for c in model.classes_]
order = np.argsort(proba)[::-1]
best_code, best_p = classes[order[0]], float(proba[order[0]])

with right:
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
    sup = int(rf_report.loc[best_code, "support"])
    if f1 < 0.80:
        st.warning(
            f"Kelas ini termasuk yang sulit bagi model: F1 pada data uji {f1:.2f} (support {sup}). "
            "Cek juga kandidat lain di bawah."
        )
    else:
        st.caption(f"F1 kelas ini pada data uji: {f1:.2f} (support {sup}).")

    st.markdown("**3 kandidat teratas**")
    top = pd.DataFrame({
        "Kelas": [classes[i].replace("_", " ") for i in order[:3]],
        "Probabilitas": [float(proba[i]) for i in order[:3]],
    })
    fig = px.bar(
        top.iloc[::-1], x="Probabilitas", y="Kelas", orientation="h",
        text=top.iloc[::-1]["Probabilitas"].map(lambda v: f"{v * 100:.1f}%"),
    )
    fig.update_layout(xaxis_range=[0, 1], height=200, margin=dict(l=0, r=0, t=10, b=0))
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, width="stretch")

st.info(
    "Ini keluaran model machine learning untuk keperluan tugas, bukan saran medis. "
    "Skor tinggi hanya berarti model mampu meniru label pada dataset, bukan bukti bahwa diet "
    "tersebut cocok secara klinis. Untuk kondisi hipertensi atau diabetes, konsultasikan dengan "
    "tenaga kesehatan."
)
