"""NutriMatch — dashboard Streamlit (entry point).

Jalankan lokal:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="NutriMatch",
    page_icon="🥗",
    layout="wide",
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
