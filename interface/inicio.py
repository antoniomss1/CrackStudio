import streamlit as st

from cracklab import registry

st.title("CrackLab")
st.write(
    "Ferramenta para aplicar, configurar e comparar técnicas de processamento digital "
    "de imagens na análise de rachaduras em superfícies de concreto. Todos os métodos "
    "executados aqui são as implementações do `crack.py`, sem simplificações."
)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Processamento individual")
    st.write("Uma imagem, um método, parâmetros ajustáveis, original e resultado lado a lado.")
    st.page_link("interface/processamento.py", label="Abrir processamento individual")
with c2:
    st.subheader("Comparação de algoritmos")
    st.write("Vários métodos aplicados à mesma imagem original, em grade, com tempos.")
    st.page_link("interface/comparacao.py", label="Abrir comparação")
with c3:
    st.subheader("Experimentos")
    st.write("Benchmark 1-NN sobre o dataset Positive/Negative, com métricas de "
             "classificação, gráficos, painéis e histórico.")
    st.page_link("interface/experimentos.py", label="Abrir experimentos")

st.divider()
st.subheader("Métodos disponíveis")
rows = [{"configuração": k, "família": registry.FAMILIES[f].title,
         "origem": registry.PRESET_ORIGIN[k], "parâmetros": registry.describe_params(f, p),
         "saída": registry.POLARITY[f]}
        for k, (f, p) in registry.PRESETS.items()]
st.dataframe(rows, hide_index=True, width="stretch")
