import streamlit as st

st.title("Sobre o projeto")
st.markdown("""
Trabalho da disciplina de Processamento Digital de Imagens.

**Referência principal.** Chen, C.; Seo, H.; Jun, C.; Zhao, Y. (2022). *A potential crack
region method to detect crack using image processing of multiple thresholding.*
Signal, Image and Video Processing, 16, 1673–1681.

**Métodos.** Todos vêm do `crack.py` (preservado em `legacy/crack.py`):

- PCRM orientado ao artigo (`pcrm`) e uma adaptação declarada para concreto (`pcrm_adapted`),
  que não deve ser lida como reprodução literal;
- métodos de comparação: baseline em cinza, Otsu com sete pré-processamentos e três variantes
  morfológicas (Tabela 3 de Lionnie et al., 2022), mais a ablação `morph3_bin`;
- GrabCut com quatro inicializações (proposta do grupo).

Um teste automatizado garante que as saídas do CrackLab são idênticas às do script original.

**Dataset.** Imagens Positive (com rachadura) e Negative (sem rachadura) de concreto.
Há rótulos por imagem, não máscaras por pixel, por isso o CrackLab não exibe métricas de
segmentação (IoU, Dice).

**Experimentos.** A página de Experimentos executa o benchmark do `legacy/crack.py` em um
processo separado e registra cada execução (configuração, log, CSVs e painéis) em
`results/runs/`.

**Classificação vs. segmentação.** No benchmark, a saída de cada método é reduzida a um vetor
de pixels e classificada por 1-NN. A acurácia mede o quanto essa representação separa as
classes, não a qualidade do contorno da rachadura.
""")
