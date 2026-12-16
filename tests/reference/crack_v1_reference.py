#!/usr/bin/env python3
"""
Benchmark de algoritmos de processamento de imagens para classificação de
imagens de concreto com/sem rachaduras. Inclui métodos anteriores, variações
com GrabCut e uma implementação do PCRM de Chen et al. (2022).

O benchmark transforma a saída 2D de cada método em vetor de características
e avalia a classificação com 1-NN euclidiano e validação cruzada 2-fold.
O PCRM é uma implementação orientada pelo artigo; aproximações inevitáveis
por detalhes não especificados estão documentadas junto às funções.

Estrutura esperada do dataset (Özgenel, Kaggle "Concrete Crack Images for Classification"):
    <data>/Positive/*.jpg     (com rachadura)
    <data>/Negative/*.jpg     (sem rachadura)

Uso:
    python crack.py --data ./dataset --n-per-class 100
    python crack.py --data ./dataset --methods baseline otsu morph3 grabcut_otsu
    python crack.py --data ./dataset --methods all
    python crack.py --data ./dataset --methods pcrm pcrm_adapted --debug-pcrm
    python crack.py --list-methods

Dependências:  pip install opencv-python numpy scikit-learn

Recursos/correções:
  - "--methods all" expande a lista antes da validação.
  - Elemento estruturante horizontal de line_se mantém exatamente L pixels.
  - imread via imdecode funciona com acentos no caminho (Windows).
  - cv2.setNumThreads(1) nos workers evita competição com o Pool.
  - Falhas/degenerações do GrabCut são contadas e reportadas no CSV.
  - morph3_bin permite testar Otsu antes da morfologia.
  - pcrm implementa o fluxo orientado ao artigo; pcrm_adapted adapta o LSA
    e o pré-processamento ao dataset de concreto.
  - --debug-pcrm salva imagens intermediárias (Positive e Negative) das duas
    variantes para inspecionar pré-processamento, desvio, Otsu, fusão e Niblack.
  - o mapa de threshold Niblack é calculado antes da fusão, conforme a ordem
    visual da Figura 7 do artigo; isso corrige uma inversão importante da
    implementação anterior.

Referência do PCRM:
  Chen, C.; Seo, H.; Jun, C.; Zhao, Y. (2022). A potential crack region
  method to detect crack using image processing of multiple thresholding.
  Signal, Image and Video Processing, 16, 1673-1681.
"""
import argparse
import csv
import glob
import multiprocessing as mp
import os
import time
from functools import partial

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# Contadores compartilhados entre workers: [falhas do cv2.grabCut, inicializações degeneradas]
GC_COUNTERS = None


def _init_worker(counters):
    global GC_COUNTERS
    GC_COUNTERS = counters
    cv2.setNumThreads(1)


def _count(i):
    if GC_COUNTERS is not None:
        with GC_COUNTERS.get_lock():
            GC_COUNTERS[i] += 1


def imread(path):
    """Leitura robusta a caminhos com acento (cv2.imread falha no Windows)."""
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Não consegui ler a imagem: {path}")
    return img


# ----------------------------------------------------------------------------
# 1. Pré-processamento (Seção "Design of Proposed System" do artigo)
# ----------------------------------------------------------------------------

def preprocess(gray, kind):
    if kind == "none":
        return gray
    if kind == "median":
        return cv2.medianBlur(gray, 5)
    if kind == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if kind == "laplacian":
        return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
    if kind == "log":  # Laplacian of Gaussian
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_16S, ksize=3))
    if kind == "sobel":
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
        return cv2.convertScaleAbs(cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                                                   cv2.convertScaleAbs(gy), 0.5, 0))
    if kind == "prewitt":
        kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        ky = kx.T
        gx = cv2.filter2D(gray, cv2.CV_32F, kx)
        gy = cv2.filter2D(gray, cv2.CV_32F, ky)
        return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# 2. Otsu
# ----------------------------------------------------------------------------

def otsu(gray):
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def seg_otsu(bgr, pre="none"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return otsu(preprocess(gray, pre))


# ----------------------------------------------------------------------------
# 3. Morfologia matemática (equivalente ao strel('line', L, graus) do MATLAB)
# ----------------------------------------------------------------------------

def line_se(length, angle_deg):
    """Elemento estruturante em forma de linha."""
    length = int(length)
    if angle_deg % 180 == 0:                   # horizontal: exatamente L pixels
        return np.ones((1, length), np.uint8)
    if angle_deg % 180 == 90:                  # vertical
        return np.ones((length, 1), np.uint8)
    size = length | 1                          # tamanho ímpar
    k = np.zeros((size, size), np.uint8)
    c = size // 2
    r = (length - 1) / 2.0
    dx = int(round(r * np.cos(np.deg2rad(angle_deg))))
    dy = int(round(-r * np.sin(np.deg2rad(angle_deg))))
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
    return k


def remove_interior(binary):
    """Equivalente ao bwmorph(BW,'remove'): mantém só pixels de borda."""
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.subtract(binary, cv2.erode(binary, cross))


def seg_morph(bgr, erosion_len=3, outline=True, pre="none", binary_first=False):
    """
    morph1: closing(L=3,180°) -> opening(L=18,95°) -> erosão(L=3,180°)
            -> binariza -> remove interior -> dilatação(L=2,180°)
    morph2: igual, mas erosão com L=2
    morph3: closing -> opening -> erosão (sem remover interior, sem dilatar)
    SUPOSIÇÕES: (1) o artigo não diz em que momento binariza; usamos Otsu
    depois da erosão, apenas quando precisamos de 'remover interior'.
    (2) a morfologia roda em cinza (binary_first=True binariza antes: ablação).
    (3) comprimento da erosão do morph3 não é dado; assumimos 3.
    """
    gray = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), pre)
    x = otsu(gray) if binary_first else gray
    x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, line_se(3, 180))
    x = cv2.morphologyEx(x, cv2.MORPH_OPEN, line_se(18, 95))
    x = cv2.erode(x, line_se(erosion_len, 180))
    if not outline:
        return x
    b = otsu(x)
    b = remove_interior(b)
    return cv2.dilate(b, line_se(2, 180))


# ----------------------------------------------------------------------------
# 4. GrabCut (contribuição nossa) - inicialização por máscara
# ----------------------------------------------------------------------------

def _init_mask(gray, init):
    """Devolve máscara inicial do GrabCut (valores cv2.GC_*)."""
    if init == "otsu":
        # pixels escuros (abaixo de Otsu) = provável rachadura
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return np.where(inv > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")

    if init == "sure":
        # extremos viram "certeza", meio fica provável
        t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
        m[gray < t] = cv2.GC_PR_FGD
        m[gray < 0.6 * t] = cv2.GC_FGD
        m[gray > 1.1 * t] = cv2.GC_BGD
        return m

    if init == "blackhat":
        # black-hat realça estruturas escuras e finas (rachaduras)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)
        t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
        m[bh > t] = cv2.GC_PR_FGD
        m[bh > 1.5 * t] = cv2.GC_FGD
        return m

    raise ValueError(init)


def seg_grabcut(bgr, init="otsu", pre="median", iters=5):
    """
    Retorna máscara binária 0/255 (255 = rachadura provável).
    Se a inicialização for degenerada (poucos pixels FG ou BG), devolve a
    própria máscara inicial (GrabCut precisa de amostras nas duas classes).
    Falhas e degenerações são contadas em GC_COUNTERS.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = preprocess(gray, pre)
    bgr_in = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if pre != "none" else bgr

    if init == "rect":
        h, w = gray.shape
        mask = np.zeros(gray.shape, np.uint8)
        rect = (int(0.05 * w), int(0.05 * h), int(0.9 * w), int(0.9 * h))
        mode = cv2.GC_INIT_WITH_RECT
    else:
        mask = _init_mask(gray, init)
        rect = None
        mode = cv2.GC_INIT_WITH_MASK
        n_fg = np.count_nonzero((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
        n_bg = mask.size - n_fg
        if n_fg < 50 or n_bg < 50:
            _count(1)
            return ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr_in, mask, rect, bgd, fgd, iters, mode)
    except cv2.error:
        _count(0)
    return ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255


# ----------------------------------------------------------------------------
# 5. PCRM - Potential Crack Region Method (Chen et al., 2022)
# ----------------------------------------------------------------------------

# Parâmetros descritos no artigo:
#   - vale escuro: V < 50;
#   - contraste das bordas: I1 e I2 > 70;
#   - janela: R = 3 * W, onde W é a maior largura detectada pelo LSA;
#   - Niblack: k = -0.2;
#   - filtragem de sinalização: pixels > 150 são substituídos pela média.
#
# Decisões de implementação:
#   - filtro de média 3x3, pois o artigo não informa o kernel;
#   - S/E são aproximados pela primeira transição crescente a partir do vale
#     que ultrapassa contraste 70;
#   - o tamanho da janela é limitado ao maior ímpar que cabe na imagem;
#   - estatísticas locais calculadas com boxFilter e borda refletida;
#   - a imagem de limiar local (m + k*sigma) é calculada sobre a imagem
#     pré-processada, ANTES da fusão com a região potencial. A Figura 7 do
#     artigo apresenta essa imagem local separadamente e depois a utiliza na
#     segmentação da imagem fundida. A implementação anterior calculava
#     média/desvio DEPOIS da fusão, o que tornava as áreas preenchidas com 255
#     produzirem limiar 255 e acabarem classificadas incorretamente como preto.
#
# Há duas variantes no benchmark:
#   pcrm          : configuração orientada ao artigo, com lane_filter=True
#                   e W=max(larguras), como descrito pelos autores.
#   pcrm_adapted  : adaptação declarada para concreto: sem equalização de
#                   histograma nem filtragem de faixas; usa a região de maior
#                   desvio local e estimativa robusta de W (percentil 75,
#                   com rejeição de larguras implausíveis e limite R=31).
#
# A variante adaptada não deve ser confundida com uma reprodução literal.


def pcrm_grayscale_max(bgr):
    """Equação (1): V = max(R, G, B). A ordem BGR/RGB não altera o máximo."""
    if bgr.ndim == 2:
        return bgr.copy()
    return np.max(bgr, axis=2).astype(np.uint8)


def pcrm_histogram_equalization(gray):
    """Equalização do histograma em escala de cinza (Eq. 2)."""
    return cv2.equalizeHist(gray)


def pcrm_filter_lane_lines(equalized, threshold=150):
    """Eq. (3): troca pixels acima do limiar pela média global da imagem."""
    out = equalized.copy()
    mean_value = int(np.clip(np.rint(np.mean(equalized)), 0, 255))
    out[equalized > threshold] = mean_value
    return out


def _pcrm_find_profile_widths(profile, valley_max=50, contrast_threshold=70):
    """Estima larguras S-E em um perfil de intensidades.

    Aproxima o LSA descrito na Seção 5.2. São procurados vales abaixo de 50;
    a partir do ponto mínimo V, busca-se uma transição crescente em cada lado
    cujo contraste em relação a V ultrapasse 70. O artigo não detalha a regra
    discreta de escolha de S/E, por isso esta aproximação fica documentada.
    """
    p = np.asarray(profile, dtype=np.int16)
    if p.size < 3:
        return []

    dark = p < valley_max
    changes = np.diff(np.r_[False, dark, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1

    widths = []
    for start, end in zip(starts, ends):
        valley = int(start + np.argmin(p[start:end + 1]))
        valley_value = int(p[valley])

        left_edge = None
        previous = valley_value
        for pos in range(valley - 1, -1, -1):
            current = int(p[pos])
            if current - previous > 0 and current - valley_value > contrast_threshold:
                left_edge = pos
                break
            previous = current

        right_edge = None
        previous = valley_value
        for pos in range(valley + 1, p.size):
            current = int(p[pos])
            if current - previous > 0 and current - valley_value > contrast_threshold:
                right_edge = pos
                break
            previous = current

        if left_edge is not None and right_edge is not None:
            width = right_edge - left_edge
            if width > 0:
                widths.append(int(width))
    return widths


def pcrm_collect_widths(preprocessed, valley_max=50, contrast_threshold=70):
    """Coleta as larguras S-E obtidas nas varreduras horizontal e vertical."""
    widths = []
    for row in preprocessed:
        widths.extend(_pcrm_find_profile_widths(
            row, valley_max=valley_max, contrast_threshold=contrast_threshold
        ))
    for col_idx in range(preprocessed.shape[1]):
        widths.extend(_pcrm_find_profile_widths(
            preprocessed[:, col_idx], valley_max=valley_max,
            contrast_threshold=contrast_threshold
        ))
    return widths


def _pcrm_odd_window(width, min_dim, max_window=None):
    """Converte W em R=3W e garante um kernel ímpar que caiba na imagem."""
    max_odd = min_dim if min_dim % 2 == 1 else min_dim - 1
    if max_odd < 1:
        return 1
    window = max(1, 3 * int(width))
    if window % 2 == 0:
        window += 1
    if max_window is not None:
        cap = min(int(max_window), max_odd)
        if cap % 2 == 0:
            cap -= 1
        window = min(window, max(1, cap))
    return max(1, min(window, max_odd))


def pcrm_estimate_window_size(preprocessed, valley_max=50,
                              contrast_threshold=70):
    """Janela da variante orientada ao artigo: R=3*maior largura detectada."""
    widths = pcrm_collect_widths(preprocessed, valley_max, contrast_threshold)
    estimated_width = max(1, max(widths)) if widths else 1
    window = _pcrm_odd_window(estimated_width, min(preprocessed.shape))
    return window


def pcrm_estimate_window_size_adapted(preprocessed, valley_max=50,
                                      contrast_threshold=70,
                                      max_window=31, fallback_width=3):
    """Estima janela robusta para concreto (adaptação, não regra do artigo).

    O máximo global é sensível a um único perfil escuro longo. Para reduzir
    esse efeito, descartamos estimativas maiores que 20% da menor dimensão da
    imagem e usamos o percentil 75 das larguras restantes. A janela fica
    limitada a 31 pixels. Se nenhuma largura plausível for encontrada, usamos
    W=3 (R=9). Esses valores são parâmetros experimentais explícitos.
    """
    widths = pcrm_collect_widths(preprocessed, valley_max, contrast_threshold)
    min_dim = min(preprocessed.shape)
    plausible_max = max(3, int(round(min_dim * 0.20)))
    plausible = [w for w in widths if 1 <= w <= plausible_max]

    if plausible:
        estimated_width = max(1, int(round(float(np.percentile(plausible, 75)))))
    else:
        estimated_width = int(fallback_width)

    window = _pcrm_odd_window(
        estimated_width, min_dim=min_dim, max_window=max_window
    )
    return window


def _local_mean_std(gray, window_size):
    """Média e desvio-padrão locais usando janela quadrada."""
    src = gray.astype(np.float32)
    ksize = (int(window_size), int(window_size))
    mean = cv2.boxFilter(
        src, ddepth=-1, ksize=ksize, normalize=True,
        borderType=cv2.BORDER_REFLECT_101
    )
    mean_square = cv2.boxFilter(
        src * src, ddepth=-1, ksize=ksize, normalize=True,
        borderType=cv2.BORDER_REFLECT_101
    )
    variance = np.maximum(mean_square - mean * mean, 0.0)
    return mean, np.sqrt(variance)


def _pcrm_process(bgr, lane_filter, width_strategy, equalize=True,
                  potential_polarity="low", lane_threshold=150,
                  mean_ksize=3, valley_max=50, contrast_threshold=70,
                  niblack_k=-0.2, adapted_max_window=31,
                  adapted_fallback_width=3):
    """Pipeline comum. Retorna máscara, imagens intermediárias e metadados."""
    if bgr is None or bgr.size == 0:
        raise ValueError("Imagem vazia recebida pelo PCRM.")
    if mean_ksize < 1 or mean_ksize % 2 == 0:
        raise ValueError("mean_ksize precisa ser um inteiro ímpar positivo.")

    # 1) Pré-processamento (Seção 4.1).
    gray = pcrm_grayscale_max(bgr)
    enhanced = pcrm_histogram_equalization(gray) if equalize else gray.copy()
    lane_filtered = (
        pcrm_filter_lane_lines(enhanced, threshold=lane_threshold)
        if lane_filter else enhanced.copy()
    )
    mean_filtered = cv2.blur(lane_filtered, (mean_ksize, mean_ksize))

    # 2) LSA: estima W e define R=3W.
    detected_widths = pcrm_collect_widths(
        mean_filtered, valley_max=valley_max,
        contrast_threshold=contrast_threshold
    )
    if width_strategy == "max":
        estimated_width = max(1, max(detected_widths)) if detected_widths else 1
        window_size = _pcrm_odd_window(estimated_width, min(mean_filtered.shape))
        used_widths = detected_widths
    elif width_strategy == "robust":
        min_dim = min(mean_filtered.shape)
        plausible_max = max(3, int(round(min_dim * 0.20)))
        used_widths = [w for w in detected_widths if 1 <= w <= plausible_max]
        if used_widths:
            estimated_width = max(
                1, int(round(float(np.percentile(used_widths, 75))))
            )
        else:
            estimated_width = int(adapted_fallback_width)
        window_size = _pcrm_odd_window(
            estimated_width, min_dim,
            max_window=adapted_max_window
        )
    else:
        raise ValueError(f"Estratégia de janela PCRM desconhecida: {width_strategy}")

    # 3) Média e desvio locais da imagem pré-processada.
    #    Estes mapas também produzem o threshold local de Niblack (Fig. 7d).
    local_mean, local_std = _local_mean_std(mean_filtered, window_size)
    deviation_u8 = np.clip(np.rint(local_std), 0, 255).astype(np.uint8)
    local_threshold = local_mean + (float(niblack_k) * local_std)

    # 4) Otsu global sobre a imagem de desvio-padrão (Seção 5.3.2).
    otsu_threshold, _ = cv2.threshold(
        deviation_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if potential_polarity == "low":
        # PCRM do artigo: a região potencial corresponde à classe C0 (<= T).
        potential_region = deviation_u8 <= otsu_threshold
    elif potential_polarity == "high":
        # Adaptação ao concreto: nos recortes inspecionados, a rachadura e suas
        # bordas produziram resposta local mais alta que o fundo relativamente
        # uniforme. Usa-se C1 (> T), mudança de domínio explicitamente marcada.
        potential_region = deviation_u8 > otsu_threshold
    else:
        raise ValueError(f"Polaridade de desvio desconhecida: {potential_polarity}")

    # 5) Fusão (Eqs. 13-16): mantém P na região potencial e satura o restante.
    fused = np.where(potential_region, mean_filtered, 255).astype(np.uint8)

    # 6) Limiarização local (Eq. 17). O threshold vem dos mapas locais de P,
    #    calculados ANTES da fusão, e é aplicado à imagem fundida F.
    segmented = np.where(fused <= local_threshold, 0, 255).astype(np.uint8)

    stages = {
        "01_grayscale_max": gray,
        "02_equalized_or_gray": enhanced,
        "03_after_lane_filter": lane_filtered,
        "04_mean_filtered": mean_filtered,
        "05_local_deviation": deviation_u8,
        "06_potential_region": np.where(potential_region, 255, 0).astype(np.uint8),
        "07_fused": fused,
        "08_local_threshold": np.clip(np.rint(local_threshold), 0, 255).astype(np.uint8),
        "09_final_mask": segmented,
    }
    metadata = {
        "equalization_enabled": bool(equalize),
        "lane_filter": bool(lane_filter),
        "lane_threshold": int(lane_threshold),
        "width_strategy": width_strategy,
        "potential_polarity": potential_polarity,
        "detected_width_count": len(detected_widths),
        "used_width_count": len(used_widths),
        "estimated_width": int(estimated_width),
        "window_size": int(window_size),
        "otsu_deviation_threshold": float(otsu_threshold),
        "niblack_k": float(niblack_k),
        "detected_widths_sample": detected_widths[:100],
        "used_widths_sample": used_widths[:100],
    }
    return segmented, stages, metadata


def seg_pcrm(bgr, lane_filter=True, lane_threshold=150, mean_ksize=3,
             valley_max=50, contrast_threshold=70, niblack_k=-0.2):
    """PCRM orientado ao artigo: filtragem de sinalização e W máximo."""
    segmented, _, _ = _pcrm_process(
        bgr, lane_filter=lane_filter, width_strategy="max",
        equalize=True, potential_polarity="low",
        lane_threshold=lane_threshold, mean_ksize=mean_ksize,
        valley_max=valley_max, contrast_threshold=contrast_threshold,
        niblack_k=niblack_k
    )
    return segmented


def seg_pcrm_adapted(bgr, mean_ksize=3, valley_max=50,
                     contrast_threshold=70, niblack_k=-0.2,
                     max_window=31, fallback_width=3):
    """PCRM adaptado para concreto: sem equalização/faixas, polaridade C1 e LSA robusto.

    Nos recortes inspecionados, a equalização realçou ruídos da textura e a
    região de maior desvio local isolou melhor a rachadura. Por isso, esta
    variante usa o grayscale sem equalização e seleciona desvio > Otsu.
    O percentil 75, a rejeição de larguras acima de 20% da menor dimensão,
    o limite R=31 e W=3 como fallback são escolhas experimentais para este
    domínio, não parâmetros publicados pelos autores.
    """
    segmented, _, _ = _pcrm_process(
        bgr, lane_filter=False, width_strategy="robust",
        equalize=False, potential_polarity="high",
        mean_ksize=mean_ksize, valley_max=valley_max,
        contrast_threshold=contrast_threshold, niblack_k=niblack_k,
        adapted_max_window=max_window,
        adapted_fallback_width=fallback_width
    )
    return segmented

# ----------------------------------------------------------------------------
# 5. Registro de métodos  (nome -> função que recebe BGR e devolve imagem 2D)
# ----------------------------------------------------------------------------

METHODS = {
    # --- reprodução do artigo (Tabela 3) ---
    "baseline":        lambda bgr: cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
    "otsu":            partial(seg_otsu, pre="none"),
    "otsu_median":     partial(seg_otsu, pre="median"),
    "otsu_gaussian":   partial(seg_otsu, pre="gaussian"),
    "otsu_laplacian":  partial(seg_otsu, pre="laplacian"),
    "otsu_log":        partial(seg_otsu, pre="log"),
    "otsu_sobel":      partial(seg_otsu, pre="sobel"),
    "otsu_prewitt":    partial(seg_otsu, pre="prewitt"),
    "morph1":          partial(seg_morph, erosion_len=3, outline=True),
    "morph2":          partial(seg_morph, erosion_len=2, outline=True),
    "morph3":          partial(seg_morph, outline=False),
    # --- ablação: Otsu antes da morfologia ---
    "morph3_bin":      partial(seg_morph, outline=False, binary_first=True),
    # --- PCRM de Chen et al. (2022) ---
    "pcrm":            partial(seg_pcrm, lane_filter=True),
    # --- PCRM adaptado para imagens de concreto ---
    "pcrm_adapted":    partial(seg_pcrm_adapted),
    # --- nossa proposta: GrabCut ---
    "grabcut_otsu":        partial(seg_grabcut, init="otsu", pre="median"),
    "grabcut_otsu_nopre":  partial(seg_grabcut, init="otsu", pre="none"),
    "grabcut_otsu_gauss":  partial(seg_grabcut, init="otsu", pre="gaussian"),
    "grabcut_sure":        partial(seg_grabcut, init="sure", pre="median"),
    "grabcut_blackhat":    partial(seg_grabcut, init="blackhat", pre="median"),
    "grabcut_rect":        partial(seg_grabcut, init="rect", pre="none"),
}

DEFAULT_METHODS = ["baseline", "otsu", "otsu_median", "morph3", "pcrm",
                   "pcrm_adapted", "grabcut_otsu", "grabcut_blackhat"]


# ----------------------------------------------------------------------------
# 6. Dataset, extração de características e avaliação
# ----------------------------------------------------------------------------

def list_images(data_dir, n_per_class, seed):
    rng = np.random.RandomState(seed)
    paths, labels = [], []
    for cls, label in (("Positive", 1), ("Negative", 0)):
        files = sorted(glob.glob(os.path.join(data_dir, cls, "*.jp*g")) +
                       glob.glob(os.path.join(data_dir, cls, "*.png")))
        if not files:
            raise SystemExit(f"Nenhuma imagem em {data_dir}/{cls}")
        rng.shuffle(files)
        files = files[:n_per_class]
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels)


def extract(args):
    method_name, path, size = args
    bgr = imread(path)
    out = METHODS[method_name](bgr)
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return out.reshape(-1)


def two_fold_accuracy(X, y, seed):
    """Validação cruzada 2-fold com 1-NN euclidiano, como no artigo."""
    idx = np.random.RandomState(seed).permutation(len(X))
    h = len(X) // 2
    a, b = idx[:h], idx[h:]
    accs = []
    for tr, te in ((a, b), (b, a)):
        knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean", n_jobs=-1)
        knn.fit(X[tr], y[tr])
        accs.append(knn.score(X[te], y[te]))
    return float(np.mean(accs))


def save_examples(method_name, paths, labels, out_dir, size, k=4):
    """Salva painel (original em cima, resultado embaixo) para o relatório."""
    pos = [p for p, l in zip(paths, labels) if l == 1][: k // 2]
    neg = [p for p, l in zip(paths, labels) if l == 0][: k // 2]
    cols_top, cols_bot = [], []
    for p in pos + neg:
        img = imread(p)
        bgr = cv2.resize(img, (size, size))
        seg = cv2.resize(METHODS[method_name](img), (size, size))
        if seg.ndim == 2:
            seg = cv2.cvtColor(seg, cv2.COLOR_GRAY2BGR)
        cols_top.append(bgr)
        cols_bot.append(seg)
    panel = np.vstack([np.hstack(cols_top), np.hstack(cols_bot)])
    ok, buf = cv2.imencode(".png", panel)          # imencode: seguro com acentos
    if ok:
        buf.tofile(os.path.join(out_dir, f"example_{method_name}.png"))



def _write_png(path, image):
    """Salva PNG inclusive em caminhos com caracteres não ASCII."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Não foi possível codificar imagem: {path}")
    buf.tofile(path)


def save_pcrm_diagnostics(path, label, out_dir):
    """Salva etapas internas do PCRM original e adaptado para uma imagem."""
    bgr = imread(path)
    variants = {
        "pcrm_original": dict(
            lane_filter=True, width_strategy="max", equalize=True,
            potential_polarity="low", lane_threshold=150
        ),
        "pcrm_adapted": dict(
            lane_filter=False, width_strategy="robust", equalize=False,
            potential_polarity="high", lane_threshold=150
        ),
    }
    for variant, config in variants.items():
        segmented, stages, metadata = _pcrm_process(
            bgr,
            lane_filter=config["lane_filter"],
            width_strategy=config["width_strategy"],
            equalize=config["equalize"],
            potential_polarity=config["potential_polarity"],
            lane_threshold=config["lane_threshold"],
        )
        target_dir = os.path.join(out_dir, "pcrm_diagnostics", f"{variant}_{label}")
        os.makedirs(target_dir, exist_ok=True)
        for filename, image in stages.items():
            _write_png(os.path.join(target_dir, f"{filename}.png"), image)

        # Sobreposição: pixels classificados como rachadura (preto na máscara)
        # são destacados em vermelho para facilitar a inspeção visual.
        overlay = bgr.copy()
        crack_pixels = segmented == 0
        if np.any(crack_pixels):
            overlay[crack_pixels] = (0, 0, 255)
        _write_png(os.path.join(target_dir, "10_overlay.png"), overlay)

        with open(os.path.join(target_dir, "metadata.txt"), "w", encoding="utf-8") as f:
            f.write(f"Imagem: {path}\n")
            for key, value in metadata.items():
                f.write(f"{key}: {value}\n")


def save_pcrm_debug_examples(paths, labels, out_dir):
    """Gera diagnósticos de uma Positive e uma Negative da amostra selecionada."""
    positive = next((p for p, y in zip(paths, labels) if int(y) == 1), None)
    negative = next((p for p, y in zip(paths, labels) if int(y) == 0), None)
    if positive is not None:
        save_pcrm_diagnostics(positive, "positive", out_dir)
    if negative is not None:
        save_pcrm_diagnostics(negative, "negative", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="pasta com Positive/ e Negative/")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                    help="lista de métodos ou 'all'")
    ap.add_argument("--n-per-class", type=int, default=500,
                    help="imagens por classe (artigo: 2000; GrabCut é lento)")
    ap.add_argument("--size", type=int, default=64,
                    help="lado do vetor de características (artigo não especifica)")
    ap.add_argument("--repeats", type=int, default=3,
                    help="repetições do 2-fold com seeds diferentes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--debug-pcrm", action="store_true",
                    help="salva etapas intermediárias do PCRM original e adaptado")
    ap.add_argument("--list-methods", action="store_true")
    args = ap.parse_args()

    if args.list_methods:
        print("\n".join(METHODS))
        return
    if not args.data:
        ap.error("--data é obrigatório")

    # expandir "all" ANTES de validar
    if args.methods == ["all"]:
        args.methods = list(METHODS)
    unknown = [m for m in args.methods if m not in METHODS]
    if unknown:
        ap.error(f"métodos desconhecidos: {unknown}. Use --list-methods")

    os.makedirs(args.out, exist_ok=True)
    paths, y = list_images(args.data, args.n_per_class, args.seed)
    print(f"{len(paths)} imagens ({int(y.sum())} com rachadura, "
          f"{int((1 - y).sum())} sem) | vetor {args.size}x{args.size}\n")

    counters = mp.Array("i", 2)       # [falhas grabCut, inicializações degeneradas]
    _init_worker(counters)            # também no processo principal (save_examples)

    rows = []
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(counters,)) as pool:
        for m in args.methods:
            with counters.get_lock():
                counters[0] = counters[1] = 0
            t0 = time.time()
            feats = pool.map(extract, [(m, p, args.size) for p in paths], chunksize=16)
            X = np.asarray(feats, dtype=np.float32)
            dt = time.time() - t0
            fails, degen = counters[0], counters[1]
            accs = [two_fold_accuracy(X, y, args.seed + r) for r in range(args.repeats)]
            mean, std = 100 * np.mean(accs), 100 * np.std(accs)
            rows.append((m, mean, std, dt, fails, degen))
            extra = f"  [grabcut: {fails} falhas, {degen} inits degeneradas]" \
                if m.startswith("grabcut") else ""
            print(f"{m:<22s} acc = {mean:6.2f}% ± {std:4.2f}   ({dt:6.1f}s){extra}")
            save_examples(m, paths, y, args.out, 160)

    if args.debug_pcrm:
        save_pcrm_debug_examples(paths, y, args.out)
        print(f"Diagnósticos do PCRM salvos em: {os.path.join(args.out, 'pcrm_diagnostics')}/")

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "accuracy_mean_%", "accuracy_std_%", "extract_time_s",
                    "grabcut_failures", "grabcut_degenerate_inits"])
        w.writerows(rows)

    print("\n=== Tabela final do benchmark (1-NN euclidiano, validação 2-fold) ===")
    print(f"{'Método':<22s} {'Acurácia (%)':>14s} {'Tempo (s)':>10s}")
    for m, mean, std, dt, _, _ in sorted(rows, key=lambda r: -r[1]):
        print(f"{m:<22s} {mean:8.2f} ± {std:4.2f} {dt:10.1f}")
    print(f"\nResultados e imagens de exemplo em: {args.out}/")


if __name__ == "__main__":
    main()
