# CrackLab

Ferramenta em Streamlit para aplicar, configurar e comparar técnicas de processamento
digital de imagens na análise de rachaduras em concreto. Os algoritmos são os do
`crack.py` original; o benchmark roda a partir de `legacy/crack.py`, pela página
Experimentos ou pelo terminal.

## Estrutura

```
CrackLab/
├── app.py                  # entrada: streamlit run app.py
├── cracklab/               # núcleo, sem dependência de interface
│   ├── algorithms.py       # seções 0–5 do crack.py (inclui PCRM), lógica inalterada
│   ├── registry.py         # metadados, parâmetros, execução cronometrada
│   ├── imageio.py          # decodificação, validação, PNG
│   └── experiments.py      # lança o benchmark em processo separado, histórico
├── interface/              # páginas Streamlit
├── legacy/crack.py         # benchmark (CLI) com acréscimos compatíveis
├── tools/                  # gerador de dataset sintético
├── tests/                  # equivalência, compatibilidade do CLI, métricas, interface
│   └── reference/          # cópia congelada do crack.py original
├── dataset/                # Positive/ e Negative/ (não versionado)
├── docs/OPCOES.md          # guia de todas as opções
└── results/runs/           # uma pasta por execução de experimento
```

## Instalação (ambiente virtual)

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Se o PowerShell bloquear o script de ativação:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Execução

```bash
streamlit run app.py          # abre http://localhost:8501 (tema: menu ⋮)
python -m pytest -q           # confere equivalência com o crack.py
python legacy/crack.py --data ./dataset --n-per-class 100   # benchmark pelo terminal
```

Guia completo das opções: [docs/OPCOES.md](docs/OPCOES.md).

## Observações metodológicas

- O GrabCut usa o gerador aleatório global do OpenCV. Sem semente, o resultado pode
  variar entre execuções e com o número de workers (inclusive no crack.py original).
  Na interface a semente vem ativada nos Experimentos; no CLI (`--gc-seed`) vem desativada.
- Experimentos: métricas de classificação (Precision, Recall, F1, matriz de confusão;
  classe positiva = Positive), com média ± dp entre repetições. Dois tempos: total do
  lote (medida original) e médio por imagem (só o algoritmo).
- Para testar sem o dataset real: `python tools/make_synthetic_dataset.py --out ./dataset_sintetico`
  (execuções com esses dados ficam marcadas como SINTÉTICAS).
- Polaridade das saídas: no Otsu, branco = fundo claro; no GrabCut, branco = rachadura provável; no PCRM, preto = rachadura.
- As etapas intermediárias do PCRM vêm do próprio `_pcrm_process` (as mesmas do `--debug-pcrm`).
- O dataset tem rótulos por imagem, não máscaras por pixel; não há métricas de segmentação.
