import pandas as pd
import plotly.express as px
import streamlit as st

from utils import artifacts_ready, load_meta, parse_diet

artifacts_ready()
meta = load_meta()
fmt = lambda n: f"{int(n):,}".replace(",", ".")

st.title("🧠 Tentang Model")

# ---------------------------------------------------------------- spesifikasi
st.subheader("Model final: Random Forest")
st.markdown(
    "Dipilih karena weighted F1, macro F1, dan AUC tertinggi pada data uji group-aware, serta "
    "skor CV yang lebih tinggi daripada Decision Tree."
)
p = meta["rf_params"]
spec = pd.DataFrame({
    "Hyperparameter": list(p.keys()),
    "Nilai": [str(v) for v in p.values()],
})
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Hyperparameter (hasil GridSearchCV)**")
    st.dataframe(spec, hide_index=True, width="stretch")
    with st.expander("Decision Tree pembanding"):
        st.dataframe(
            pd.DataFrame({"Hyperparameter": list(meta["dt_params"].keys()),
                          "Nilai": [str(v) for v in meta["dt_params"].values()]}),
            hide_index=True, width="stretch",
        )
with c2:
    st.markdown("**Preprocessing (dalam pipeline)**")
    st.dataframe(pd.DataFrame({
        "Fitur": ["Sex, Hypertension, Diabetes", "Level, Fitness Goal, Fitness Type", "Age, Height, Weight, BMI", "Diet (target)"],
        "Perlakuan": ["OneHotEncoder (drop if binary)", "OrdinalEncoder", "Passthrough", "LabelEncoder (10 kelas)"],
    }), hide_index=True, width="stretch")
    st.caption("Tuning: GridSearchCV, scoring weighted F1, CV 5-fold group-aware.")

# ---------------------------------------------------------------- dataset
st.subheader("Dataset")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Baris mentah", fmt(meta["n_raw"]))
d2.metric("Baris dianalisis", fmt(meta["n_clean"]))
d3.metric("Profil fitur unik", fmt(meta["n_profiles"]))
d4.metric("Latih / uji", f"{fmt(meta['n_train'])} / {fmt(meta['n_test'])}")

dist = pd.DataFrame(meta["class_counts"])
fig = px.bar(dist, x="kelas_kode", y="jumlah", text=dist["persentase"].map(lambda v: f"{v:.1f}%"),
             labels={"kelas_kode": "Kelas", "jumlah": "Jumlah record"})
fig.update_traces(textposition="outside")
fig.update_layout(height=340, margin=dict(t=10))
st.plotly_chart(fig, width="stretch")
st.caption("Distribusi kelas tidak seimbang: Diet 4 sekitar 35% data, Diet 2 dan Diet 3 masing-masing sekitar 3%.")

with st.expander("Isi 10 paket diet"):
    for code, text in meta["classes"].items():
        st.markdown(f"**{code.replace('_', ' ')}**")
        secs = parse_diet(text)
        st.write(" | ".join(f"{n}: {i}" for n, i in secs) if secs else text)
    st.caption("Ejaan pada isi diet mengikuti dataset asli, termasuk beberapa salah ketik.")

# ---------------------------------------------------------------- batasan
st.subheader("Keterbatasan")
st.markdown(
    """
- **Validitas klinis belum teruji.** Akurasi tinggi hanya menunjukkan model dapat mereproduksi label dataset, bukan bahwa diet tersebut tepat untuk seseorang.
- **Fitness Goal bergantung pada kategori BMI.** Di dataset, Underweight/Normal selalu bertujuan naik berat dan Overweight/Obesitas selalu turun berat, sehingga fitur ini tidak memberi informasi di luar BMI. Karena itu dashboard menurunkannya otomatis.
- **Kelas minoritas lebih lemah.** Diet 2 dan Diet 3 punya F1 terendah dan sering tertukar.
- **Banyak profil berulang.** Karena itu evaluasi utama memakai split group-aware.
- **Generalisasi ke pengguna di luar dataset belum dibuktikan.**
    """
)
ov = meta.get("overlap", {})
if ov:
    with st.expander("Detail kebocoran profil: random split vs group-aware"):
        st.dataframe(pd.DataFrame(ov).T.round(2), width="stretch")
