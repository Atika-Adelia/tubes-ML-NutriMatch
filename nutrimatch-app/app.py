"""NutriMatch — dashboard Streamlit (entry point).

Jalankan lokal:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="NutriMatch",
    page_icon="🥗",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --nutri-ink: #26382f;
        --nutri-muted: #68796f;
        --nutri-green: #6fae8d;
        --nutri-green-dark: #4f886b;
        --nutri-mint: #dff3e7;
        --nutri-cream: #f8fcf9;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 8% 5%, rgba(205, 238, 216, 0.95), transparent 28rem),
            radial-gradient(circle at 92% 12%, rgba(232, 246, 221, 0.78), transparent 24rem),
            linear-gradient(135deg, #f7fcf8 0%, #edf7f0 100%);
        color: var(--nutri-ink);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(160deg, rgba(232, 247, 237, 0.94), rgba(205, 232, 215, 0.82));
        border-right: 1px solid rgba(111, 174, 141, 0.18);
        box-shadow: 12px 0 32px rgba(83, 128, 105, 0.08);
        backdrop-filter: blur(18px);
    }

    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] h3 {
        color: var(--nutri-green-dark);
        letter-spacing: -0.02em;
    }

    [data-testid="stSidebar"] [data-testid="stPageLink"] {
        border: 1px solid transparent;
        border-radius: 14px;
        margin: 0.18rem 0;
        transition: 0.18s ease;
    }

    [data-testid="stSidebar"] [data-testid="stPageLink"]:hover {
        background: rgba(255, 255, 255, 0.58);
        border-color: rgba(111, 174, 141, 0.22);
        transform: translateX(2px);
    }

    [data-testid="stSidebar"] [aria-selected="true"],
    [data-testid="stSidebar"] [data-selected="true"] {
        background: rgba(255, 255, 255, 0.72) !important;
        border-color: rgba(111, 174, 141, 0.28) !important;
        box-shadow: 0 8px 18px rgba(79, 136, 107, 0.10);
    }

    h1, h2, h3 {
        color: var(--nutri-ink) !important;
    }

    h1 {
        font-size: 2.35rem;
        letter-spacing: -0.035em;
    }

    [data-testid="stCaptionContainer"],
    .stCaption {
        color: var(--nutri-muted) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.58);
        border: 1px solid rgba(111, 174, 141, 0.18) !important;
        border-radius: 18px;
        box-shadow: 0 12px 32px rgba(70, 112, 89, 0.08);
        backdrop-filter: blur(14px);
    }

    [data-testid="stMetric"],
    [data-testid="stMetric"] > div {
        background: rgba(255, 255, 255, 0.48);
        border-radius: 16px;
    }

    [data-testid="stMetric"] {
        border: 1px solid rgba(111, 174, 141, 0.16);
        padding: 0.85rem 1rem;
        box-shadow: 0 8px 24px rgba(70, 112, 89, 0.06);
    }

    [data-testid="stMetricLabel"] {
        color: var(--nutri-muted);
    }

    [data-testid="stMetricValue"] {
        color: var(--nutri-green-dark);
    }

    [data-testid="stExpander"],
    [data-testid="stExpander"] details {
        background: rgba(255, 255, 255, 0.52) !important;
        border: 1px solid rgba(111, 174, 141, 0.16) !important;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(70, 112, 89, 0.05);
    }

    [data-testid="stTabs"] [role="tab"] {
        border-radius: 10px 10px 0 0;
        color: var(--nutri-muted);
    }

    [data-testid="stTabs"] [aria-selected="true"] {
        color: var(--nutri-green-dark);
        border-bottom-color: var(--nutri-green);
    }

    [data-testid="stInfo"],
    [data-testid="stWarning"] {
        border-radius: 14px;
        border: 1px solid rgba(111, 174, 141, 0.18);
        backdrop-filter: blur(10px);
    }

    [data-testid="stInfo"] {
        background: rgba(222, 242, 230, 0.74);
    }

    [data-testid="stWarning"] {
        background: rgba(250, 244, 214, 0.82);
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid rgba(111, 174, 141, 0.16);
        border-radius: 14px;
        overflow: hidden;
        background: rgba(255, 255, 255, 0.48);
        box-shadow: 0 8px 24px rgba(70, 112, 89, 0.05);
    }

    [data-testid="stRadio"] [role="radiogroup"] label,
    [data-testid="stCheckbox"] label {
        background: rgba(255, 255, 255, 0.34);
        border-radius: 10px;
        padding: 0.25rem 0.5rem;
    }

    [data-testid="stNumberInput"] input {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(111, 174, 141, 0.22);
        border-radius: 11px;
    }

    [data-testid="stPlotlyChart"] {
        background: rgba(255, 255, 255, 0.42);
        border: 1px solid rgba(111, 174, 141, 0.14);
        border-radius: 16px;
        padding: 0.35rem;
        box-shadow: 0 8px 24px rgba(70, 112, 89, 0.05);
    }

    hr {
        border-color: rgba(111, 174, 141, 0.16);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("views/rekomendasi.py", title="Rekomendasi Diet", icon="🥗", default=True),
    st.Page("views/performa.py", title="Performa Model", icon="📊"),
    st.Page("views/tentang.py", title="Tentang Model", icon="🧠"),
]

with st.sidebar:
    st.markdown("### NutriMatch")
    st.caption("Tugas Besar Machine Learning\n\nSistem rekomendasi diet dengan Random Forest")

st.navigation(pages).run()
