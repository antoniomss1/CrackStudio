"""CrackLab — ponto de entrada.  Execute:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="CrackLab", page_icon="🧱", layout="wide")

pages = [
    st.Page("interface/inicio.py", title="Início", default=True),
    st.Page("interface/processamento.py", title="Processamento individual"),
    st.Page("interface/comparacao.py", title="Comparação de algoritmos"),
    st.Page("interface/experimentos.py", title="Experimentos"),
    st.Page("interface/sobre.py", title="Sobre o projeto"),
]
nav = st.navigation(pages)
st.sidebar.caption("Tema claro/escuro: menu ⋮ no canto superior direito.")
nav.run()
