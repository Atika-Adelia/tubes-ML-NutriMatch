import pandas as pd
import plotly.express as px
import streamlit as st

from utils import artifacts_ready, load_csv, load_meta


# -----------------------------------------------------------------------------
# NutriMatch visual theme: Poppins + pastel-green glassmorphism
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    :root {
        --nm-ink: #294638;
        --nm-muted: #6d8276;
        --nm-green: #79B694;
        --nm-green-dark: #47775b;
        --nm-mint: #e8f3eb;
        --nm-glass: rgba(255, 255, 255, 0.58);
        --nm-glass-border: rgba(255, 255, 255, 0.84);
        --nm-shadow: 0 10px 30px rgba(65, 105, 78, 0.08);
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

    h1, h2, h3, h4 {
        color: #294f3a !important;
        font-family: 'Poppins', sans-serif !important;
        letter-spacing: -0.45px;
    }
    h1 { font-weight: 700 !important; }
    h2, h3 { font-weight: 600 !important; }

    p, label, span, div {
        font-family: 'Poppins', sans-serif;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--nm-muted) !important;
    }

    /* Glass cards for bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--nm-glass) !important;
        border: 1px solid var(--nm-glass-border) !important;
        border-radius: 21px !important;
        box-shadow: var(--nm-shadow) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-radius: 21px !important;
    }

    /* Compact metric cards */
    [data-testid="stMetric"] {
        min-height: 105px;
        padding: 0.78rem 0.88rem;
        border-radius: 17px;
        background: rgba(255, 255, 255, 0.66);
        border: 1px solid rgba(255, 255, 255, 0.92);
        box-shadow: 0 5px 17px rgba(65, 105, 78, 0.065);
        backdrop-filter: blur(13px);
        -webkit-backdrop-filter: blur(13px);
    }
    [data-testid="stMetricLabel"] p {
        color: #718679 !important;
        font-size: 0.72rem !important;
        font-weight: 500 !important;
        line-height: 1.3 !important;
    }
    [data-testid="stMetricValue"] {
        color: #315a42 !important;
        font-size: clamp(1.05rem, 1.45vw, 1.35rem) !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.68rem !important;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 7px;
        background: rgba(220, 239, 227, 0.48);
        border: 1px solid rgba(255, 255, 255, 0.82);
        border-radius: 14px;
        padding: 5px;
    }
    [data-baseweb="tab"] {
        border-radius: 10px;
        color: var(--nm-muted);
    }
    [aria-selected="true"][data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.9);
        color: var(--nm-green-dark) !important;
    }

    /* Tables and charts */
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stPlotlyChart"] {
        background: rgba(255, 255, 255, 0.48);
        border: 1px solid rgba(255, 255, 255, 0.76);
        border-radius: 17px;
        padding: 7px;
        box-shadow: 0 7px 22px rgba(47, 91, 68, 0.045);
        overflow: hidden;
    }

    /* Controls */
    [data-testid="stRadio"] label,
    [data-testid="stToggle"] label {
        color: #405d4c !important;
        font-weight: 500 !important;
        font-size: 0.86rem !important;
    }

    [data-testid="stAlert"] {
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.72) !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(225, 240, 228, 0.96), rgba(238, 247, 239, 0.94)) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.8);
    }

    hr { border-color: rgba(91, 132, 101, 0.16) !important; }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stMetric"] {
            min-height: 90px;
            padding: 0.65rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load evaluation artifacts
# -----------------------------------------------------------------------------
artifacts_ready()
meta = load_meta()
metrics = load_csv("metrics_summary.csv")
rs = load_csv("random_split_comparison.csv")
rf_rep = load_csv("random_forest_classification_report.csv")
dt_rep = load_csv("decision_tree_classification_report.csv")


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def diet_rows(report: pd.DataFrame) -> pd.DataFrame:
    """Return only Diet_* class rows, safely handling a non-string index."""
    report = report.copy()
    report.index = report.index.map(str)
    return report.loc[report.index.str.startswith("Diet_")]


def style_plot(fig, height: int = 380):
    """Apply the NutriMatch transparent pastel-green Plotly styling."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=18, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.20)",
        font=dict(family="Poppins, sans-serif", color="#294638", size=11),
        legend=dict(
            bgcolor="rgba(255,255,255,0.45)",
            bordercolor="rgba(255,255,255,0.7)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(95,135,105,0.12)",
        zerolinecolor="rgba(95,135,105,0.18)",
        linecolor="rgba(95,135,105,0.18)",
    )
    fig.update_yaxes(
        gridcolor="rgba(95,135,105,0.12)",
        zerolinecolor="rgba(95,135,105,0.18)",
        linecolor="rgba(95,135,105,0.18)",
    )
    return fig


# -----------------------------------------------------------------------------
# Page heading and evaluation context
# -----------------------------------------------------------------------------
st.title("📊 Performa Model")
st.caption(
    f"Evaluasi utama memakai split group-aware: {meta['n_train']:,} data latih dan "
    f"{meta['n_test']:,} data uji, tanpa profil fitur identik di kedua sisi.".replace(",", ".")
)


# -----------------------------------------------------------------------------
# Summary: Random Forest vs Decision Tree
# -----------------------------------------------------------------------------
st.subheader("Ringkasan: Random Forest vs Decision Tree")
rf = metrics.loc["Random Forest"]
dt = metrics.loc["Decision Tree"]

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    metric_names = (
        "Weighted F1",
        "Macro F1",
        "AUC weighted OVR",
        "Balanced Accuracy",
    )
    for col, name in zip((c1, c2, c3, c4), metric_names):
        col.metric(
            name,
            f"{rf[name]:.4f}",
            delta=f"{rf[name] - dt[name]:+.4f} vs DT",
        )
    st.caption(
        "Angka utama menunjukkan skor Random Forest, sedangkan delta menunjukkan selisih "
        "terhadap Decision Tree. Selisih yang kecil berarti RF sedikit lebih unggul, "
        "bukan jauh lebih baik."
    )


tab_tbl, tab_bar = st.tabs(["📋 Tabel metrik", "📈 Grafik metrik"])
with tab_tbl:
    with st.container(border=True):
        st.dataframe(metrics.round(4).T, width="stretch")
with tab_bar:
    with st.container(border=True):
        plot_df = (
            metrics.drop(columns=["CV best weighted F1"], errors="ignore")
            .reset_index()
            .melt(id_vars="Model", var_name="Metrik", value_name="Skor")
        )
        fig = px.bar(
            plot_df,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            color_discrete_map={
                "Random Forest": "#79B694",
                "Decision Tree": "#C7DEC9",
            },
            labels={"Metrik": "Metrik evaluasi", "Skor": "Skor"},
        )
        fig.update_yaxes(range=[0.85, 1.0])
        style_plot(fig, height=390)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Sumbu Y dimulai dari 0,85 agar selisih skor lebih mudah diamati. "
            "Rentang sumbu ini dapat memperbesar kesan visual perbedaan antarmodel."
        )


# -----------------------------------------------------------------------------
# F1 score by diet class
# -----------------------------------------------------------------------------
st.subheader("F1 per kelas")


def per_class(report: pd.DataFrame, model_name: str) -> pd.DataFrame:
    data = diet_rows(report)[["f1-score", "support"]].copy()
    data["Model"] = model_name
    data.index.name = "Kelas"
    return data.reset_index().rename(columns={"f1-score": "F1"})


pc = pd.concat(
    [
        per_class(rf_rep, "Random Forest"),
        per_class(dt_rep, "Decision Tree"),
    ],
    ignore_index=True,
)

with st.container(border=True):
    fig = px.bar(
        pc,
        x="Kelas",
        y="F1",
        color="Model",
        barmode="group",
        hover_data=["support"],
        color_discrete_map={
            "Random Forest": "#79B694",
            "Decision Tree": "#C7DEC9",
        },
        labels={"Kelas": "Kelas diet", "F1": "F1-score", "support": "Jumlah data"},
    )
    fig.update_yaxes(range=[0.6, 1.0])
    style_plot(fig, height=400)
    st.plotly_chart(fig, width="stretch")

weak = diet_rows(rf_rep).sort_values("f1-score").head(2)
if not weak.empty:
    weak_summary = ", ".join(
        f"{class_name.replace('_', ' ')} (F1 {row['f1-score']:.3f}, "
        f"support {int(row['support'])})"
        for class_name, row in weak.iterrows()
    )
    st.caption(
        f"Kelas tersulit untuk RF: {weak_summary}. "
        "Keduanya kelas kecil dengan isi diet yang mirip, sehingga mudah tertukar."
    )


# -----------------------------------------------------------------------------
# Confusion matrix
# -----------------------------------------------------------------------------
st.subheader("Confusion matrix")
with st.container(border=True):
    cc1, cc2 = st.columns([1, 1])
    which = cc1.radio(
        "Model",
        ["Random Forest", "Decision Tree"],
        horizontal=True,
    )
    norm = cc2.toggle("Normalisasi per baris (recall)", value=False)

    confusion_file = (
        "random_forest_confusion_matrix.csv"
        if which == "Random Forest"
        else "decision_tree_confusion_matrix.csv"
    )
    cm = load_csv(confusion_file)
    if norm:
        cm = cm.div(cm.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0)

    fig = px.imshow(
        cm,
        text_auto=".2f" if norm else True,
        color_continuous_scale=["#F3F8F3", "#D5E9DA", "#91BE9E", "#47775B"],
        aspect="auto",
        labels={"x": "Prediksi", "y": "Aktual", "color": "Nilai"},
    )
    style_plot(fig, height=540)
    st.plotly_chart(fig, width="stretch")
    if norm:
        st.caption(
            "Setiap baris dinormalisasi terhadap jumlah data aktual pada kelas tersebut. "
            "Nilai diagonal menunjukkan recall per kelas."
        )


# -----------------------------------------------------------------------------
# Random split comparison
# -----------------------------------------------------------------------------
st.subheader("Pembanding: random split (skema paper)")
ov = meta.get("overlap", {})
rs_ov = ov.get("Random split (paper)", {})

with st.container(border=True):
    st.markdown(
        "Model dilatih ulang dengan hyperparameter yang sama pada random split biasa, hanya untuk "
        "dibandingkan dengan paper. Skor di sini cenderung lebih optimistis."
    )
    st.dataframe(rs.round(4), width="stretch")

    if rs_ov:
        st.warning(
            f"Pada random split, {int(rs_ov['profil_pernah_muncul_di_train'])} baris uji "
            f"({rs_ov['persen']:.1f}%) memiliki profil fitur yang sudah ada di data latih, "
            f"dan {int(rs_ov['profil_sama_target_beda'])} di antaranya bertarget berbeda. "
            "Pada split group-aware angka ini 0, sehingga split group-aware dipakai "
            "sebagai hasil evaluasi utama."
        )
