# CrackLab — Guia de opções (versão 0.2)

Este documento descreve tudo o que a versão atual do CrackLab oferece, o que cada opção faz
e de onde vem cada valor: processamento individual, comparação, experimentos (benchmark) pela
interface e pela linha de comando.

---

## 1. Como abrir

```bash
# dentro da pasta CrackLab, com o ambiente virtual ativado
streamlit run app.py
```

O navegador abre em `http://localhost:8501`.

### Tema claro e escuro

O app tem dois temas configurados em `.streamlit/config.toml`:

| Tema   | Fundo     | Painéis/widgets | Texto     | Destaque  |
|--------|-----------|-----------------|-----------|-----------|
| Claro  | `#F3F4F4` | `#E2E5E6`       | `#1C2226` | `#1F5F8B` |
| Escuro | `#14181B` | `#222A30`       | `#E3E7E9` | `#6BAED6` |

Por padrão, o app segue o tema do sistema operacional ou do navegador. Para trocar
manualmente, abra o menu **⋮** no canto superior direito e escolha **System**, **Light** ou
**Dark**. A barra lateral lembra onde fica essa opção.

O seletor de tema no menu foi verificado no Streamlit 1.68. O `requirements.txt` exige
`streamlit>=1.50`.

---

## 2. Navegação

| Página | O que faz |
|---|---|
| **Início** | Apresentação, atalhos e tabela com os 20 métodos (configuração, família, origem, parâmetros e polaridade da saída). |
| **Processamento individual** | Uma imagem e um método, com parâmetros ajustáveis, original e resultado lado a lado. |
| **Comparação de algoritmos** | Uma imagem e vários métodos, em grade, com tempos, tabela e etapas do PCRM. |
| **Experimentos** | Benchmark 1-NN sobre o dataset Positive/Negative, com métricas de classificação, gráficos, painéis e histórico de execuções. |
| **Sobre o projeto** | Referências, origem dos métodos e a distinção entre classificação e segmentação. |


---

## 3. Entrada de imagem

Esta parte vale para as páginas de processamento e de comparação.

| Opção | Detalhes |
|---|---|
| **Origem: Arquivo** | Formatos aceitos: jpg, jpeg, png, bmp, tif, tiff e webp. O limite é de 25 MB por arquivo. |
| **Origem: Câmera** | Usa a webcam pelo navegador (`st.camera_input`). O navegador pede permissão. |
| **Validação** | A imagem é decodificada com `cv2.imdecode`, no mesmo formato BGR de 3 canais do `crack.py`. Arquivo vazio, corrompido ou em formato não suportado gera uma mensagem de erro, sem travar o app. |
| **Reduzir para 1024 px** | Só aparece quando o maior lado passa de 1024 px. Vem marcada por padrão, porque o GrabCut fica muito lento em imagens grandes. A redução usa `INTER_AREA` e fica registrada. |
| **Identificação** | O app calcula um hash (SHA-1) da imagem. Se você trocar a imagem, os resultados antigos aparecem com um aviso para executar de novo. |

O dataset (227×227 px) nunca aciona a redução.

---

## 4. Processamento individual

### 4.1 Modo "Do crack.py"

Neste modo você escolhe uma das 20 configurações do dicionário `METHODS` do `crack.py`,
exatamente como o benchmark as usa. O padrão é `grabcut_otsu`.

| Configuração | Família | Origem | Parâmetros | Saída |
|---|---|---|---|---|
| `baseline` | Baseline | Lionnie et al. (2022) | — | níveis de cinza |
| `otsu` | Otsu | Lionnie et al. (2022) | pre=none | branco = acima do limiar |
| `otsu_median` | Otsu | Lionnie et al. (2022) | pre=median | idem |
| `otsu_gaussian` | Otsu | Lionnie et al. (2022) | pre=gaussian | idem |
| `otsu_laplacian` | Otsu | Lionnie et al. (2022) | pre=laplacian | idem |
| `otsu_log` | Otsu | Lionnie et al. (2022) | pre=log | idem |
| `otsu_sobel` | Otsu | Lionnie et al. (2022) | pre=sobel | idem |
| `otsu_prewitt` | Otsu | Lionnie et al. (2022) | pre=prewitt | idem |
| `morph1` | Morfologia | Lionnie et al. (2022) | erosion_len=3, outline=True | contorno binário |
| `morph2` | Morfologia | Lionnie et al. (2022) | erosion_len=2, outline=True | contorno binário |
| `morph3` | Morfologia | Lionnie et al. (2022) | outline=False | níveis de cinza |
| `morph3_bin` | Morfologia | ablação | outline=False, binary_first=True | binária |
| `pcrm` | PCRM | Chen et al. (2022) | lane_filter=True (demais no padrão) | preto = rachadura |
| `pcrm_adapted` | PCRM adaptado | adaptação para concreto | padrões | preto = rachadura |
| `grabcut_otsu` | GrabCut | proposta | init=otsu, pre=median | branco = rachadura provável |
| `grabcut_otsu_nopre` | GrabCut | proposta | init=otsu, pre=none | idem |
| `grabcut_otsu_gauss` | GrabCut | proposta | init=otsu, pre=gaussian | idem |
| `grabcut_sure` | GrabCut | proposta | init=sure, pre=median | idem |
| `grabcut_blackhat` | GrabCut | proposta | init=blackhat, pre=median | idem |
| `grabcut_rect` | GrabCut | proposta | init=rect, pre=none | idem |

### 4.2 Modo "Personalizada"

Neste modo você escolhe a família e ajusta os parâmetros. Só aparecem parâmetros que as funções
originais já aceitam; valores fixos dentro do código (por exemplo, os elementos estruturantes
L=3/180° e L=18/95° da morfologia, ou o black-hat 15×15 do GrabCut) não são ajustáveis.

**Otsu** (`seg_otsu`)

| Parâmetro | Opções | Padrão |
|---|---|---|
| Pré-processamento | Nenhum, Mediana 5×5, Gaussiano 5×5, Laplaciano 3×3, LoG, Sobel, Prewitt | Nenhum |

**Morfologia** (`seg_morph`)

| Parâmetro | Faixa | Padrão | Observação |
|---|---|---|---|
| Comprimento da erosão | 1–15 px | 3 | morph1 = 3, morph2 = 2 |
| Extrair contorno | sim/não | sim | Otsu → remove interior → dilata |
| Binarizar antes | sim/não | não | ablação `morph3_bin` |
| Pré-processamento | as mesmas 7 opções do Otsu | Nenhum | |

**PCRM orientado ao artigo** (`seg_pcrm`)

| Parâmetro | Faixa | Padrão | Fonte do padrão |
|---|---|---|---|
| Filtrar sinalização | sim/não | sim | artigo |
| Limiar da sinalização | 0–255 | 150 | artigo |
| Kernel do filtro de média | 1–15, só ímpares | 3 | suposição do código |
| LSA: vale escuro (V <) | 0–255 | 50 | artigo |
| LSA: contraste das bordas (>) | 0–255 | 70 | artigo |
| Niblack k | −1,0 a 1,0 (passo 0,05) | −0,2 | artigo |

Nesta variante, as seguintes escolhas são fixas: equalização de histograma ligada, W igual à
maior largura detectada e região potencial de baixo desvio (C0).

**PCRM adaptado para concreto** (`seg_pcrm_adapted`)

| Parâmetro | Faixa | Padrão | Fonte do padrão |
|---|---|---|---|
| Kernel do filtro de média | 1–15, só ímpares | 3 | suposição do código |
| LSA: vale escuro | 0–255 | 50 | artigo |
| LSA: contraste das bordas | 0–255 | 70 | artigo |
| Niblack k | −1,0 a 1,0 | −0,2 | artigo |
| Janela máxima R | 3–101, só ímpares | 31 | experimental |
| W de reserva | 1–20 | 3 | experimental |

Nesta variante, as seguintes escolhas são fixas: sem equalização, sem filtro de sinalização,
W pelo percentil 75 das larguras de até 20% da menor dimensão e região de alto desvio (C1).

**GrabCut** (`seg_grabcut`)

| Parâmetro | Opções/faixa | Padrão |
|---|---|---|
| Inicialização | otsu, sure, blackhat, rect | otsu |
| Pré-processamento | as mesmas 7 opções | Mediana 5×5 |
| Iterações | 1–20 | 5 |

Com algum pré-processamento selecionado, o GrabCut recebe a imagem em cinza replicada em 3
canais. Esse é o comportamento do `crack.py`.

**Baseline** não tem parâmetros.

### 4.3 Semente do OpenCV

A opção **Fixar semente do OpenCV** vem desmarcada por padrão, que é o comportamento original.
Quando marcada, o app chama `cv2.setRNGSeed(semente)` imediatamente antes do método.

Ela só afeta o GrabCut. O GrabCut inicializa seus modelos com k-means usando o gerador global do
OpenCV, então, sem semente, a mesma imagem pode dar resultados diferentes entre execuções. Isso
também acontece no `crack.py` original.

### 4.4 O que aparece após "Executar"

- **Original e resultado** lado a lado.
- **Tempo de execução**, medido com `time.perf_counter` em uma única execução. O valor varia de
  uma rodada para outra.
- **Tipo de saída**: binária ou em níveis de cinza.
- **Pixels brancos (%)**, para saídas binárias, ou **intensidade média**, para saídas em cinza.
  Esses números descrevem a saída; não medem a qualidade da segmentação.
- **Polaridade**: o que o branco ou o preto representam naquele método.
- **Aviso do GrabCut**, quando a inicialização é degenerada (menos de 50 pixels em uma das
  classes) ou quando o `cv2.grabCut` falha. Nesses casos a saída é a própria máscara inicial.
- **Etapas intermediárias e metadados**, só para o PCRM e o PCRM adaptado. As etapas vêm do
  próprio `_pcrm_process`, as mesmas que o `--debug-pcrm` salva:
  1. Cinza V = max(R, G, B)
  2. Equalização (ou o cinza, na variante adaptada)
  3. Filtro de sinalização
  4. Filtro de média (P)
  5. Desvio-padrão local
  6. Região potencial (Otsu sobre o desvio)
  7. Fusão (F)
  8. Limiar local de Niblack
  9. Máscara final

  Junto com as etapas aparecem a sobreposição (pixels pretos da máscara em vermelho) e a tabela
  de metadados. Os metadados são: equalização ligada ou não, filtro de sinalização e seu limiar,
  estratégia de W, polaridade da região potencial, número de larguras detectadas e usadas, W
  estimado, janela R, limiar de Otsu do desvio e k.
- **Registro da execução** (JSON): método, família, parâmetros completos, tempo, semente, dados
  da entrada (arquivo, tamanho, redução, hash), contadores do GrabCut e metadados do PCRM.
- **Baixar resultado (PNG)**: a saída do método, no tamanho processado.

---

## 5. Comparação de algoritmos

| Opção | Detalhes |
|---|---|
| **Métodos** | Seleção múltipla entre as 20 configurações. O padrão é o `DEFAULT_METHODS` do `crack.py`: baseline, otsu, otsu_median, morph3, pcrm, pcrm_adapted, grabcut_otsu e grabcut_blackhat. |
| **Colunas da grade** | 2, 3 ou 4. |
| **Fixar semente** | Igual à seção 4.3. A mesma semente é aplicada antes de cada método, então a ordem de execução não altera o resultado do GrabCut. |
| **Executar comparação** | Mostra uma barra de progresso com o método atual. Se um método falhar, o erro aparece e os demais continuam. |

Cada método recebe uma **cópia da mesma imagem original**; nenhum resultado é usado como entrada
de outro. Há um teste automatizado que garante isso.

Resultados exibidos:

- grade com a original e cada resultado, com o tempo na legenda;
- gráfico de barras dos tempos (ms);
- tabela com método, família, origem, parâmetros, tempo, semente, se a saída é binária,
  polaridade e contadores do GrabCut;
- **Exportar tabela (CSV)**;
- **Etapas intermediárias**: uma aba para cada variante de PCRM selecionada.

Limitação: a comparação usa apenas as 20 configurações nomeadas. Configurações personalizadas
ficam só no processamento individual.

---

## 6. Experimentos

A página executa o benchmark do `legacy/crack.py`. Ele não foi reimplementado: o app chama o
próprio script em um **processo separado**, com o mesmo interpretador Python do ambiente
virtual e o `multiprocessing.Pool` original. Consequências:

- funciona igualmente em Windows e Linux, porque o `Pool` roda dentro de um script com
  `if __name__ == "__main__"`;
- o paralelismo é o mesmo do terminal (opção Workers);
- um erro no benchmark não derruba o app; o log fica salvo na pasta da execução;
- a interface continua respondendo durante a execução.

Todas as métricas desta página são de **classificação de imagens** (Positive vs. Negative). Não
medem a qualidade da segmentação por pixel.

### 6.1 Nova execução

| Opção | Padrão | Efeito (opção equivalente do CLI) |
|---|---|---|
| Pasta do dataset | `./dataset` | Pasta com `Positive/` e `Negative/`; caminho relativo à pasta do CrackLab ou absoluto (`--data`). |
| Imagens por classe | 100 (limitado ao menor número disponível) | Sorteio feito uma única vez (`--n-per-class`). |
| Repetições (2-fold) | 3 | Cada repetição usa outra partição dos folds; a amostra é a mesma (`--repeats`). |
| Tamanho do vetor | 64 | Saída redimensionada para size×size e achatada (`--size`). |
| Workers | núcleos − 1 | Processos paralelos (`--workers`). |
| Semente do sorteio e dos folds | 0 | `--seed`. |
| Semente do GrabCut | **ativada, valor 0** | `cv2.setRNGSeed` antes de cada imagem (`--gc-seed`). No CLI o padrão é desativado. |
| Todos os métodos (all) | desmarcado | Executa os 20 métodos (`--methods all`). |
| Métodos | os 8 do `DEFAULT_METHODS` | `--methods`. |
| Salvar etapas do PCRM | desmarcado | `--debug-pcrm`. |
| Anotação | vazio | Texto livre gravado no `config.json`. |

Ao digitar o caminho, a página valida a pasta com os mesmos padrões de arquivo do `crack.py`
(`*.jp*g` e `*.png`) e mostra quantas imagens há em cada classe. O botão **Iniciar execução** fica
desabilitado se o dataset for inválido, se nenhum método estiver selecionado ou se já houver
uma execução em andamento.

**Dataset sintético.** Uma pasta com o arquivo `SYNTHETIC.txt` é identificada como sintética. O
aviso aparece na validação, no histórico (`[SINTÉTICO]`) e nos resultados, e o `config.json`
registra `"synthetic": true`. Para gerar um dataset sintético de teste:

```bash
python tools/make_synthetic_dataset.py --out ./dataset_sintetico --n 50
```

Resultados com dados sintéticos servem apenas para testar a ferramenta.

### 6.2 Acompanhamento

Enquanto a execução roda, a página mostra:

- uma barra de progresso, com métodos concluídos e imagens processadas no método atual
  (atualizada a cada segundo; o `crack.py` usa `pool.imap`, que mantém a ordem e os vetores de
  `pool.map`);
- o tempo decorrido;
- o log do terminal;
- o botão **Cancelar após o método atual**. O `crack.py` verifica o pedido antes de começar cada
  método. Os métodos já concluídos ficam salvos, e a execução aparece como "cancelada".

### 6.3 Resultados

Escolha uma execução na lista **Execuções** (a mais recente aparece primeiro). Os estados
possíveis são: concluída, cancelada, falhou e interrompida (quando o app foi fechado durante a
execução). Os resultados ficam em cinco abas.

**Tabela.** Para cada método: acurácia, Precision, Recall e F1 (média e desvio-padrão entre as
repetições), tempo total, tempo por imagem, falhas do GrabCut e inicializações degeneradas.

- Classe positiva: Positive.
- O desvio-padrão é populacional (`np.std`), o mesmo usado pelo `crack.py` para a acurácia.
- **Tempo total**: tempo de relógio do método no lote paralelo, incluindo leitura das imagens e
  redimensionamento. É a medida original do `crack.py` e depende do número de workers e do
  cache de disco.
- **Tempo por imagem**: média do tempo só da chamada do algoritmo, medido dentro de cada worker
  (OpenCV com 1 thread). Não inclui leitura nem redimensionamento.

**Gráficos.**
- Acurácia (média ± dp, eixo de 0 a 100%).
- Precision, Recall e F1 lado a lado.
- Tempo por imagem e tempo total, em gráficos separados e em escala logarítmica, porque o
  GrabCut é ordens de grandeza mais lento.
- Dispersão acurácia × tempo por imagem.

**Matriz de confusão.** Escolha o método e a repetição. Em cada repetição, cada imagem é testada
exatamente uma vez (nos 2 folds), então a matriz soma 2 × imagens por classe. Abaixo aparece a
tabela de todas as repetições do método.

**Painéis de imagens.** Os painéis `example_<método>.png` do `crack.py` (2 Positive e 2 Negative;
original em cima, resultado embaixo) e, se `--debug-pcrm` foi usado, as etapas e os metadados do
PCRM. Com a semente ativada, os painéis do GrabCut usam a mesma semente.

**Arquivos.** Download de `results.csv`, `summary_extended.csv`,
`classification_per_repeat.csv`, `config.json` e `run.log`.

### 6.4 Histórico

Cada execução tem uma pasta própria, `results/runs/<AAAAMMDD-HHMMSS>/`:

| Arquivo | Conteúdo |
|---|---|
| `config.json` | Dataset (caminho, contagens, se é sintético), todos os parâmetros, anotação, comando exato executado e versões de Python, OpenCV, NumPy, scikit-learn e Streamlit. |
| `run.log` | Saída completa do terminal. |
| `results.csv` | CSV original do `crack.py`, com o mesmo formato de sempre. |
| `summary_extended.csv` | Médias e desvios de acurácia, Precision, Recall e F1, os dois tempos, contadores do GrabCut e a semente usada. |
| `classification_per_repeat.csv` | Uma linha por método e repetição: semente dos folds, as quatro métricas e TN, FP, FN e TP. |
| `run_args.json` | Argumentos recebidos pelo `crack.py`. |
| `progress.jsonl` | Eventos de progresso. |
| `exit.json` | Código de saída do processo. |
| `example_*.png`, `pcrm_diagnostics/` | Painéis e etapas do PCRM. |

## 7. Linha de comando

O benchmark continua disponível pelo terminal. Sem as opções novas, os comandos antigos
produzem os mesmos arquivos, a mesma saída e os mesmos números; isso é verificado pelos testes
contra uma cópia congelada do `crack.py` original.

```bash
python legacy/crack.py --list-methods
python legacy/crack.py --data ./dataset --n-per-class 100
python legacy/crack.py --data ./dataset --n-per-class 2000 --methods all

# com as opções novas (o que a interface usa)
python legacy/crack.py --data ./dataset --n-per-class 2000 --methods all --gc-seed 0 --extra-metrics
```

No Windows, use `legacy\crack.py` e `.\dataset`.

| Opção | Padrão | Efeito |
|---|---|---|
| `--data` | — (obrigatória) | Pasta com `Positive/` e `Negative/`. |
| `--methods` | os 8 do `DEFAULT_METHODS` | Nomes separados por espaço, ou `all`. |
| `--n-per-class` | 500 | Imagens sorteadas por classe. |
| `--size` | 64 | Tamanho do vetor (size×size). |
| `--repeats` | 3 | Repetições da validação 2-fold. |
| `--workers` | núcleos − 1 | Processos paralelos. |
| `--seed` | 0 | Sorteio das imagens e partição dos folds. |
| `--out` | `results` | Pasta de saída. |
| `--debug-pcrm` | desligado | Etapas do PCRM para uma imagem Positive e uma Negative. |
| `--list-methods` | — | Lista os métodos e sai. |
| `--gc-seed N` | **desligado** (novo) | `cv2.setRNGSeed(N)` antes de cada imagem. Torna o GrabCut reproduzível e independente do número de workers. |
| `--extra-metrics` | desligado (novo) | Grava `summary_extended.csv`, `classification_per_repeat.csv` e `run_args.json`. |
| `--progress-file F` | — (novo) | Eventos de progresso em JSON lines. |
| `--stop-file F` | — (novo) | Se o arquivo existir, para antes do próximo método e salva os métodos concluídos. |

Funções novas no `crack.py`, ao lado das existentes (`extract`, `two_fold_accuracy` e os
algoritmos não foram alterados):

- `extract_timed`: como `extract`, mas mede só o algoritmo e aceita a semente;
- `two_fold_predictions`: mesma partição e mesmo 1-NN de `two_fold_accuracy`, devolvendo as
  predições;
- `classification_metrics`: Precision, Recall, F1 e matriz de confusão.

## 8. O que o app não faz

- **Métricas de segmentação** (IoU, Dice, precisão por pixel): o dataset não tem máscaras de
  referência por pixel.
- **Etapas intermediárias de Otsu, morfologia e GrabCut**: essas funções devolvem só o
  resultado final.
- **Inverter a exibição** para uniformizar a polaridade entre métodos: proposto, aguardando
  decisão.
- **Mais de uma execução ao mesmo tempo**: o app permite uma por vez, para que elas não
  disputem a CPU e distorçam os tempos.

## 9. Testes

```bash
python -m pytest -q
```

São 62 testes, que levam cerca de 1 minuto e usam dados sintéticos gerados na hora:

- **Algoritmos**: os 20 métodos do CrackLab e do `legacy/crack.py` produzem as mesmas saídas que
  a cópia congelada do `crack.py` original (`tests/reference/crack_v1_reference.py`), pixel a
  pixel; as etapas do PCRM são as mesmas do `--debug-pcrm`.
- **Compatibilidade do CLI**: sem opções novas, os comandos geram os mesmos arquivos, o mesmo
  `results.csv` (exceto o tempo), os mesmos painéis (byte a byte) e a mesma saída de terminal;
  `--list-methods` também não muda.
- **Métricas**: um exemplo calculado à mão; divisão por zero; a acurácia de
  `two_fold_predictions` é idêntica à de `two_fold_accuracy`; a matriz soma o número de imagens;
  a média e o desvio do resumo batem com as repetições.
- **Reprodutibilidade do GrabCut**: com `--gc-seed`, os resultados e os painéis são idênticos com
  1 e 3 workers, e o vetor do benchmark é igual ao da página de processamento individual com a
  mesma semente.
- **Cancelamento**: o arquivo de parada interrompe entre métodos e preserva os concluídos.
- **Experimentos**: validação de dataset, execução completa em processo separado, histórico e
  leitura dos resultados.
- **Interface**: todas as páginas carregam sem erro.
