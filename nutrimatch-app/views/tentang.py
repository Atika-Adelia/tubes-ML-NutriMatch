import pandas as pd
import plotly.express as px
import streamlit as st

from utils import artifacts_ready, load_meta, parse_diet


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
        --nm-glass: rgba(255, 255, 255, 0.60);
        --nm-glass-border: rgba(255, 255, 255, 0.88);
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

    h1, h2, h3, h4, p, label, span, div {
        font-family: 'Poppins', sans-serif;
    }

    h1 {
        color: #294f3a !important;
        font-weight: 700 !important;
        letter-spacing: -0.65px;
    }

    h2, h3 {
        color: #315a42 !important;
        font-weight: 600 !important;
        letter-spacing: -0.25px;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--nm-muted) !important;
    }

    /* Frosted glass panels */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"] {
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
        min-height: 94px;
        padding: 0.72rem 0.82rem;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.66);
        border: 1px solid rgba(255, 255, 255, 0.92);
        box-shadow: 0 5px 16px rgba(65, 105, 78, 0.06);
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
        font-size: clamp(1.02rem, 1.35vw, 1.28rem) !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
    }

    /* Tables, charts and expanders */
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stPlotlyChart"] {
        background: rgba(255, 255, 255, 0.48);
        border: 1px solid rgba(255, 255, 255, 0.80);
        border-radius: 17px;
        padding: 7px;
        box-shadow: 0 7px 22px rgba(47, 91, 68, 0.045);
        overflow: hidden;
    }

    [data-testid="stExpander"] summary {
        color: #315a42 !important;
        font-weight: 600 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.76) !important;
    }

    hr {
        border-color: rgba(91, 132, 101, 0.16) !important;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stMetric"] {
            min-height: 86px;
            padding: 0.62rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load model metadata
# -----------------------------------------------------------------------------
artifacts_ready()
meta = load_meta()


def format_number(number) -> str:
    """Format an integer using Indonesian thousands separators."""
    return f"{int(number):,}".replace(",", ".")


def style_plot(fig, height: int = 340):
    """Apply the shared NutriMatch pastel-green chart styling."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=20, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.20)",
        font=dict(family="Poppins, sans-serif", color="#294638", size=11),
        showlegend=False,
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
# Page heading
# -----------------------------------------------------------------------------
st.title("🧠 Tentang Model")
st.caption(
    "Informasi model final, konfigurasi eksperimen, karakteristik dataset, "
    "distribusi kelas, dan batasan sistem rekomendasi NutriMatch."
)


# -----------------------------------------------------------------------------
# Model specification
# -----------------------------------------------------------------------------
st.subheader("Model final: Random Forest")
st.markdown(
    "Model Random Forest dipilih karena weighted F1, macro F1, dan AUC tertinggi "
    "pada data uji group-aware, serta skor CV yang lebih tinggi daripada Decision Tree."
)

params = meta["rf_params"]
spec = pd.DataFrame(
    {
        "Hyperparameter": list(params.keys()),
        "Nilai": [str(value) for value in params.values()],
    }
)

spec_col, preprocess_col = st.columns(2, gap="large")

with spec_col:
    with st.container(border=True):
        st.markdown("#### ⚙️ Hyperparameter Random Forest")
        st.caption("Konfigurasi terbaik yang diperoleh melalui GridSearchCV.")
        st.dataframe(spec, hide_index=True, width="stretch")

        with st.expander("Lihat hyperparameter Decision Tree pembanding"):
            dt_params = meta["dt_params"]
            dt_spec = pd.DataFrame(
                {
                    "Hyperparameter": list(dt_params.keys()),
                    "Nilai": [str(value) for value in dt_params.values()],
                }
            )
            st.dataframe(dt_spec, hide_index=True, width="stretch")

with preprocess_col:
    with st.container(border=True):
        st.markdown("#### 🧩 Preprocessing dalam pipeline")
        preprocessing = pd.DataFrame(
            {
                "Fitur": [
                    "Sex, Hypertension, Diabetes",
                    "Level, Fitness Goal, Fitness Type",
                    "Age, Height, Weight, BMI",
                    "Diet (target)",
                ],
                "Perlakuan": [
                    "OneHotEncoder (drop if binary)",
                    "OrdinalEncoder",
                    "Passthrough",
                    "LabelEncoder (10 kelas)",
                ],
            }
        )
        st.dataframe(preprocessing, hide_index=True, width="stretch")
        st.caption(
            "Tuning menggunakan GridSearchCV dengan scoring weighted F1 "
            "dan CV 5-fold group-aware."
        )


# -----------------------------------------------------------------------------
# Dataset overview
# -----------------------------------------------------------------------------
st.subheader("Dataset")
with st.container(border=True):
    d1, d2, d3, d4 = st.columns(4, gap="medium")
    d1.metric("Baris mentah", format_number(meta["n_raw"]))
    d2.metric("Baris dianalisis", format_number(meta["n_clean"]))
    d3.metric("Profil fitur unik", format_number(meta["n_profiles"]))
    d4.metric(
        "Data latih / uji",
        f"{format_number(meta['n_train'])} / {format_number(meta['n_test'])}",
    )

    st.caption(
        "Ringkasan jumlah data yang digunakan dalam proses analisis dan pembagian data."
    )


# -----------------------------------------------------------------------------
# Class distribution
# -----------------------------------------------------------------------------
st.markdown("#### Distribusi 10 kelas diet")
dist = pd.DataFrame(meta["class_counts"])
fig = px.bar(
    dist,
    x="kelas_kode",
    y="jumlah",
    text=dist["persentase"].map(lambda value: f"{value:.1f}%"),
    labels={"kelas_kode": "Kelas diet", "jumlah": "Jumlah record"},
    color_discrete_sequence=["#79B694"],
)
fig.update_traces(
    textposition="outside",
    marker_line_color="rgba(255,255,255,0.8)",
    marker_line_width=1,
    hovertemplate="Kelas: %{x}<br>Jumlah: %{y}<extra></extra>",
)
fig = style_plot(fig, height=350)
fig.update_layout(yaxis_title="Jumlah record", xaxis_title="Kelas diet")

with st.container(border=True):
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Distribusi kelas tidak seimbang: Diet 4 sekitar 35% data, sedangkan Diet 2 "
        "dan Diet 3 masing-masing sekitar 3%."
    )


# -----------------------------------------------------------------------------
# Diet package descriptions
# -----------------------------------------------------------------------------
with st.expander("🥗 Lihat isi 10 paket diet"):
    for index, (code, diet_text) in enumerate(meta["classes"].items()):
        sections = parse_diet(diet_text)
        st.markdown(f"**{code.replace('_', ' ')}**")
        if sections:
            for section_name, items in sections:
                st.markdown(f"- **{section_name}:** {items}")
        else:
            st.write(diet_text)

        if index < len(meta["classes"]) - 1:
            st.divider()

    st.caption(
        "Ejaan pada isi diet mengikuti dataset asli, termasuk beberapa salah ketik."
    )


# -----------------------------------------------------------------------------
# Limitations
# -----------------------------------------------------------------------------
st.subheader("Keterbatasan")
with st.container(border=True):
    st.markdown(
        """
        - **Validitas klinis belum teruji.** Akurasi tinggi hanya menunjukkan model dapat
          mereproduksi label dataset, bukan bahwa diet tersebut tepat untuk seseorang.
        - **Fitness Goal bergantung pada kategori BMI.** Di dataset, Underweight/Normal
          selalu bertujuan naik berat dan Overweight/Obesitas selalu turun berat, sehingga
          fitur ini tidak memberi informasi di luar BMI. Karena itu dashboard
          menurunkannya otomatis.
        - **Kelas minoritas lebih lemah.** Diet 2 dan Diet 3 punya F1 terendah dan sering
          tertukar.
        - **Banyak profil berulang.** Karena itu evaluasi utama memakai split group-aware.
        - **Generalisasi ke pengguna di luar dataset belum dibuktikan.**
        """
    )


overlap = meta.get("overlap", {})
if overlap:
    with st.expander("🔎 Detail overlap profil: random split vs group-aware"):
        overlap_df = pd.DataFrame(overlap).T.round(2)
        st.dataframe(overlap_df, width="stretch")
