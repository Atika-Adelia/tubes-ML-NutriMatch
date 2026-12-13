import pandas as pd
import plotly.express as px
import streamlit as st

from utils import artifacts_ready, load_csv, load_meta

artifacts_ready()
meta = load_meta()
metrics = load_csv("metrics_summary.csv")
rs = load_csv("random_split_comparison.csv")
rf_rep = load_csv("random_forest_classification_report.csv")
dt_rep = load_csv("decision_tree_classification_report.csv")

st.title("📊 Performa Model")
st.caption(
    f"Evaluasi utama memakai split group-aware: {meta['n_train']:,} data latih dan "
    f"{meta['n_test']:,} data uji, tanpa profil fitur identik di kedua sisi.".replace(",", ".")
)

# ---------------------------------------------------------------- ringkasan
st.subheader("Ringkasan: Random Forest vs Decision Tree")
rf, dt = metrics.loc["Random Forest"], metrics.loc["Decision Tree"]
c1, c2, c3, c4 = st.columns(4)
for col, name in zip((c1, c2, c3, c4), ("Weighted F1", "Macro F1", "AUC weighted OVR", "Balanced Accuracy")):
    col.metric(name, f"{rf[name]:.4f}", delta=f"{rf[name] - dt[name]:+.4f} vs DT")
st.caption(
    "Angka besar = Random Forest, delta = selisih terhadap Decision Tree. "
    "Selisihnya kecil, jadi RF lebih tepat dibaca 'sedikit lebih unggul', bukan 'jauh lebih baik'."
)

tab_tbl, tab_bar = st.tabs(["Tabel metrik", "Grafik metrik"])
with tab_tbl:
    st.dataframe(metrics.round(4).T, width="stretch")
with tab_bar:
    plot_df = (
        metrics.drop(columns=["CV best weighted F1"], errors="ignore")
        .reset_index().melt(id_vars="Model", var_name="Metrik", value_name="Skor")
    )
    fig = px.bar(plot_df, x="Metrik", y="Skor", color="Model", barmode="group")
    fig.update_layout(yaxis_range=[0.85, 1.0], height=380, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Sumbu Y dipotong di 0,85 supaya selisih terlihat. Perhatikan bahwa ini memperbesar kesan perbedaan.")

# ---------------------------------------------------------------- per kelas
st.subheader("F1 per kelas")
def per_class(rep, name):
    d = rep[rep.index.str.startswith("Diet_")][["f1-score", "support"]].copy()
    d["Model"] = name
    return d.reset_index().rename(columns={"index": "Kelas", "f1-score": "F1", "Unnamed: 0": "Kelas"})

pc = pd.concat([per_class(rf_rep, "Random Forest"), per_class(dt_rep, "Decision Tree")])
fig = px.bar(pc, x="Kelas", y="F1", color="Model", barmode="group", hover_data=["support"])
fig.update_layout(yaxis_range=[0.6, 1.0], height=380, margin=dict(t=10))
st.plotly_chart(fig, width="stretch")
weak = rf_rep[rf_rep.index.str.startswith("Diet_")].sort_values("f1-score").head(2)
st.caption(
    "Kelas tersulit untuk RF: "
    + ", ".join(f"{k.replace('_', ' ')} (F1 {r['f1-score']:.3f}, support {int(r['support'])})" for k, r in weak.iterrows())
    + ". Keduanya kelas kecil dengan isi diet yang mirip, sehingga mudah tertukar."
)

# ---------------------------------------------------------------- confusion matrix
st.subheader("Confusion matrix")
cc1, cc2 = st.columns([1, 1])
which = cc1.radio("Model", ["Random Forest", "Decision Tree"], horizontal=True)
norm = cc2.toggle("Normalisasi per baris (recall)", value=False)
cm = load_csv("random_forest_confusion_matrix.csv" if which == "Random Forest" else "decision_tree_confusion_matrix.csv")
if norm:
    cm = cm.div(cm.sum(axis=1), axis=0)
fig = px.imshow(
    cm, text_auto=".2f" if norm else True, color_continuous_scale="Blues", aspect="auto",
    labels=dict(x="Prediksi", y="Aktual", color="Nilai"),
)
fig.update_layout(height=520, margin=dict(t=10))
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- random split
st.subheader("Pembanding: random split (skema paper)")
ov = meta.get("overlap", {})
rs_ov = ov.get("Random split (paper)", {})
st.markdown(
    "Model dilatih ulang dengan hyperparameter yang sama pada random split biasa, hanya untuk "
    "dibandingkan dengan paper. Skor di sini cenderung lebih optimistis."
)
st.dataframe(rs.round(4), width="stretch")
if rs_ov:
    st.warning(
        f"Pada random split, {int(rs_ov['profil_pernah_muncul_di_train'])} baris uji "
        f"({rs_ov['persen']:.1f}%) memiliki profil fitur yang sudah ada di data latih, dan "
        f"{int(rs_ov['profil_sama_target_beda'])} di antaranya bertarget berbeda. "
        "Pada split group-aware angka ini 0, sehingga itulah yang dipakai sebagai hasil utama."
    )
