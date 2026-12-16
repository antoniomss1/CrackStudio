"""CrackLab — entrada e saída de imagens para a interface."""
import cv2
import numpy as np

ACCEPTED_EXT = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]
MAX_BYTES = 25 * 1024 * 1024


class ImageLoadError(Exception):
    pass


def decode(data: bytes):
    """Bytes -> imagem BGR uint8 (mesma convenção do imread do crack.py)."""
    if not data:
        raise ImageLoadError("O arquivo está vazio.")
    if len(data) > MAX_BYTES:
        raise ImageLoadError(f"Arquivo maior que {MAX_BYTES // (1024 * 1024)} MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageLoadError("Não foi possível decodificar a imagem. "
                             f"Formatos aceitos: {', '.join(ACCEPTED_EXT)}.")
    return img


def limit_size(bgr, max_side):
    """Reduz (INTER_AREA) se o maior lado passar de max_side. Retorna (img, fator)."""
    h, w = bgr.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return bgr, 1.0
    f = max_side / s
    return cv2.resize(bgr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA), f


def to_rgb(img):
    """Para exibir no Streamlit (que espera RGB)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_png(img) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ImageLoadError("Falha ao codificar PNG.")
    return buf.tobytes()


def stats(out):
    """Estatísticas simples e honestas da saída (não são métricas de qualidade)."""
    vals = np.unique(out)
    binary = vals.size <= 2 and set(vals.tolist()) <= {0, 255}
    d = {"forma": f"{out.shape[1]}×{out.shape[0]}", "binária": binary}
    if binary:
        d["pixels brancos (%)"] = round(100.0 * np.count_nonzero(out) / out.size, 2)
    else:
        d["intensidade média"] = round(float(out.mean()), 1)
    return d
