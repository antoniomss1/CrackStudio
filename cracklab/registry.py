"""
CrackLab — registro de métodos para a interface.

Descreve, para cada família de algoritmo do crack.py, quais parâmetros as
funções originais JÁ aceitam (nenhum parâmetro novo foi inventado) e mapeia
cada configuração nomeada de METHODS para (família, parâmetros).

A execução sempre chama as funções originais de cracklab.algorithms. Para o
PCRM, chama-se _pcrm_process com exatamente a configuração que seg_pcrm e
seg_pcrm_adapted usam (seg_* apenas descartam etapas e metadados); o teste
de equivalência confirma que a máscara final é idêntica.
"""
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass, field

import cv2

from . import algorithms as alg

PRE_CHOICES = ["none", "median", "gaussian", "laplacian", "log", "sobel", "prewitt"]
PRE_LABELS = {
    "none": "Nenhum",
    "median": "Mediana 5×5",
    "gaussian": "Gaussiano 5×5",
    "laplacian": "Laplaciano 3×3",
    "log": "LoG (Gaussiano + Laplaciano)",
    "sobel": "Sobel",
    "prewitt": "Prewitt",
}
GC_INIT_LABELS = {
    "otsu": "Máscara por Otsu (escuro = provável rachadura)",
    "sure": "Otsu com faixas de certeza (0,6·t e 1,1·t)",
    "blackhat": "Black-hat elíptico 15×15 + Otsu",
    "rect": "Retângulo central (90% da imagem)",
}

ORIGIN_LIONNIE = "Lionnie et al. (2022)"
ORIGIN_CHEN = "Chen et al. (2022)"
ORIGIN_ADAPT = "adaptação para concreto"
ORIGIN_ABL = "ablação"
ORIGIN_OURS = "proposta (GrabCut)"

# Polaridade da saída: o que o branco (255) representa
POLARITY = {
    "baseline": "níveis de cinza",
    "otsu": "branco = acima do limiar (fundo claro)",
    "morph": "níveis de cinza ou contorno (depende da variante)",
    "grabcut": "branco = rachadura provável",
    "pcrm": "preto = rachadura",
    "pcrm_adapted": "preto = rachadura",
}

PCRM_STAGE_LABELS = {
    "01_grayscale_max": "1. Cinza V = max(R,G,B)",
    "02_equalized_or_gray": "2. Equalização (ou cinza)",
    "03_after_lane_filter": "3. Filtro de sinalização",
    "04_mean_filtered": "4. Filtro de média (P)",
    "05_local_deviation": "5. Desvio-padrão local",
    "06_potential_region": "6. Região potencial (Otsu)",
    "07_fused": "7. Fusão (F)",
    "08_local_threshold": "8. Limiar local Niblack",
    "09_final_mask": "9. Máscara final",
}


@dataclass
class Param:
    name: str
    label: str
    kind: str                 # "choice" | "int" | "float" | "bool"
    default: object
    choices: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)
    min: float = 0
    max: float = 0
    step: float = 1
    help: str = ""


@dataclass
class Family:
    key: str
    title: str
    func: object
    origin: str
    description: str
    params: list
    trace: object = None      # opcional: bgr, **params -> (saída, etapas, metadados)


def _trace_pcrm(bgr, lane_filter=True, lane_threshold=150, mean_ksize=3,
                valley_max=50, contrast_threshold=70, niblack_k=-0.2):
    """Mesma chamada de seg_pcrm, preservando etapas e metadados."""
    return alg._pcrm_process(
        bgr, lane_filter=lane_filter, width_strategy="max",
        equalize=True, potential_polarity="low",
        lane_threshold=lane_threshold, mean_ksize=mean_ksize,
        valley_max=valley_max, contrast_threshold=contrast_threshold,
        niblack_k=niblack_k)


def _trace_pcrm_adapted(bgr, mean_ksize=3, valley_max=50, contrast_threshold=70,
                        niblack_k=-0.2, max_window=31, fallback_width=3):
    """Mesma chamada de seg_pcrm_adapted, preservando etapas e metadados."""
    return alg._pcrm_process(
        bgr, lane_filter=False, width_strategy="robust",
        equalize=False, potential_polarity="high",
        mean_ksize=mean_ksize, valley_max=valley_max,
        contrast_threshold=contrast_threshold, niblack_k=niblack_k,
        adapted_max_window=max_window, adapted_fallback_width=fallback_width)


def _pcrm_common_params():
    return [
        Param("mean_ksize", "Kernel do filtro de média", "int", 3, min=1, max=15, step=2,
              help="Ímpar. O artigo não informa o kernel; o crack.py assume 3×3."),
        Param("valley_max", "LSA: vale escuro (V <)", "int", 50, min=0, max=255,
              help="Artigo: V < 50."),
        Param("contrast_threshold", "LSA: contraste das bordas (>)", "int", 70, min=0, max=255,
              help="Artigo: I1 e I2 > 70."),
        Param("niblack_k", "Niblack k", "float", -0.2, min=-1.0, max=1.0, step=0.05,
              help="Artigo: k = −0,2."),
    ]


FAMILIES = {
    "baseline": Family(
        "baseline", "Baseline (escala de cinza)",
        lambda bgr: alg.METHODS["baseline"](bgr), ORIGIN_LIONNIE,
        "Conversão RGB → cinza, sem segmentação. Referência do benchmark.", []),
    "otsu": Family(
        "otsu", "Otsu", alg.seg_otsu, ORIGIN_LIONNIE,
        "Limiarização global de Otsu, opcionalmente após um filtro.",
        [Param("pre", "Pré-processamento", "choice", "none", PRE_CHOICES, PRE_LABELS)]),
    "morph": Family(
        "morph", "Morfologia matemática", alg.seg_morph, ORIGIN_LIONNIE,
        "Fechamento (linha L=3, 180°) → abertura (L=18, 95°) → erosão (L variável, 180°). "
        "Com contorno: Otsu → remoção do interior → dilatação (L=2, 180°).",
        [Param("erosion_len", "Comprimento da erosão (px)", "int", 3, min=1, max=15,
               help="morph1 usa 3, morph2 usa 2; o valor do morph3 não é informado (assumido 3)."),
         Param("outline", "Extrair contorno (morph1/morph2)", "bool", True),
         Param("binary_first", "Binarizar com Otsu antes da morfologia (ablação)", "bool", False),
         Param("pre", "Pré-processamento", "choice", "none", PRE_CHOICES, PRE_LABELS)]),
    "pcrm": Family(
        "pcrm", "PCRM (orientado ao artigo)", alg.seg_pcrm, ORIGIN_CHEN,
        "Cinza max(R,G,B) → equalização → filtro de sinalização → média → LSA (R = 3·W, "
        "W = maior largura) → desvio local → Otsu (região de baixo desvio, C0) → fusão → "
        "limiar local de Niblack.",
        [Param("lane_filter", "Filtrar sinalização (pixels > limiar viram a média)", "bool", True),
         Param("lane_threshold", "Limiar da sinalização", "int", 150, min=0, max=255,
               help="Artigo: 150.")] + _pcrm_common_params(),
        trace=_trace_pcrm),
    "pcrm_adapted": Family(
        "pcrm_adapted", "PCRM adaptado para concreto", alg.seg_pcrm_adapted, ORIGIN_ADAPT,
        "Sem equalização nem filtro de sinalização; região de ALTO desvio (C1); W pelo "
        "percentil 75 das larguras plausíveis (≤ 20% da menor dimensão), R limitado.",
        _pcrm_common_params() + [
            Param("max_window", "Janela máxima R (px)", "int", 31, min=3, max=101, step=2,
                  help="Escolha experimental do crack.py, não do artigo."),
            Param("fallback_width", "W quando nenhuma largura é plausível", "int", 3,
                  min=1, max=20, help="Escolha experimental do crack.py (R = 9).")],
        trace=_trace_pcrm_adapted),
    "grabcut": Family(
        "grabcut", "GrabCut", alg.seg_grabcut, ORIGIN_OURS,
        "GrabCut inicializado por máscara (ou retângulo). Saída: 255 = rachadura provável.",
        [Param("init", "Inicialização", "choice", "otsu", list(GC_INIT_LABELS), GC_INIT_LABELS),
         Param("pre", "Pré-processamento", "choice", "median", PRE_CHOICES, PRE_LABELS,
               help="Com pré-processamento, o GrabCut recebe a imagem em cinza replicada em 3 canais."),
         Param("iters", "Iterações do GrabCut", "int", 5, min=1, max=20)]),
}

# Configurações nomeadas do crack.py -> (família, parâmetros explícitos)
PRESETS = {
    "baseline":           ("baseline", {}),
    "otsu":               ("otsu", {"pre": "none"}),
    "otsu_median":        ("otsu", {"pre": "median"}),
    "otsu_gaussian":      ("otsu", {"pre": "gaussian"}),
    "otsu_laplacian":     ("otsu", {"pre": "laplacian"}),
    "otsu_log":           ("otsu", {"pre": "log"}),
    "otsu_sobel":         ("otsu", {"pre": "sobel"}),
    "otsu_prewitt":       ("otsu", {"pre": "prewitt"}),
    "morph1":             ("morph", {"erosion_len": 3, "outline": True}),
    "morph2":             ("morph", {"erosion_len": 2, "outline": True}),
    "morph3":             ("morph", {"outline": False}),
    "morph3_bin":         ("morph", {"outline": False, "binary_first": True}),
    "pcrm":               ("pcrm", {"lane_filter": True}),
    "pcrm_adapted":       ("pcrm_adapted", {}),
    "grabcut_otsu":       ("grabcut", {"init": "otsu", "pre": "median"}),
    "grabcut_otsu_nopre": ("grabcut", {"init": "otsu", "pre": "none"}),
    "grabcut_otsu_gauss": ("grabcut", {"init": "otsu", "pre": "gaussian"}),
    "grabcut_sure":       ("grabcut", {"init": "sure", "pre": "median"}),
    "grabcut_blackhat":   ("grabcut", {"init": "blackhat", "pre": "median"}),
    "grabcut_rect":       ("grabcut", {"init": "rect", "pre": "none"}),
}
assert set(PRESETS) == set(alg.METHODS), "PRESETS deve espelhar METHODS do crack.py"

PRESET_ORIGIN = {k: (ORIGIN_ABL if k == "morph3_bin" else FAMILIES[f].origin)
                 for k, (f, _) in PRESETS.items()}


def full_params(family_key, params):
    """Parâmetros completos (preenche com os defaults das funções originais)."""
    out = {p.name: p.default for p in FAMILIES[family_key].params}
    out.update(params)
    return out


def describe_params(family_key, params):
    p = full_params(family_key, params)
    return ", ".join(f"{k}={v}" for k, v in p.items()) or "—"


@dataclass
class RunResult:
    label: str
    family: str
    params: dict
    output: object            # np.ndarray 2D uint8
    seconds: float
    grabcut_failures: int = 0
    grabcut_degenerate: int = 0
    seed: object = None
    stages: dict = None       # etapas intermediárias, quando o método as fornece
    metadata: dict = None


_lock = threading.Lock()      # serializa a leitura dos contadores globais do GrabCut


def run(bgr, family_key, params, label=None, seed=None):
    """
    Executa a função original sobre UMA CÓPIA da imagem de entrada.
    Assim, comparar vários métodos nunca encadeia resultados.

    seed: se não for None, chama cv2.setRNGSeed(seed) imediatamente antes.
    O GrabCut usa o gerador global do OpenCV (k-means dos GMMs), então sem
    semente o resultado depende do histórico de chamadas. None = comportamento
    original do crack.py.
    """
    fam = FAMILIES[family_key]
    params = full_params(family_key, params)
    stages = metadata = None
    with _lock:
        counters = mp.Array("i", 2)
        prev = alg.GC_COUNTERS
        alg.GC_COUNTERS = counters          # mesmo mecanismo de contagem do crack.py
        try:
            img = bgr.copy()
            if seed is not None:
                cv2.setRNGSeed(int(seed))
            t0 = time.perf_counter()
            if fam.trace is not None:
                out, stages, metadata = fam.trace(img, **params)
            else:
                out = fam.func(img, **params)
            dt = time.perf_counter() - t0
        finally:
            alg.GC_COUNTERS = prev
        fails, degen = counters[0], counters[1]
    return RunResult(label or family_key, family_key, params, out, dt, fails, degen, seed,
                     stages, metadata)


def run_preset(bgr, name, seed=None):
    fam, params = PRESETS[name]
    return run(bgr, fam, params, label=name, seed=seed)


def crack_overlay(bgr, mask, crack_value=0):
    """Pinta de vermelho os pixels com valor crack_value (como o --debug-pcrm)."""
    over = bgr.copy()
    over[mask == crack_value] = (0, 0, 255)
    return over
