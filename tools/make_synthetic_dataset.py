"""
Gera um dataset SINTÉTICO para testar o CrackLab sem o dataset real.

    python tools/make_synthetic_dataset.py --out ./dataset_sintetico --n 50

As imagens são texturas de concreto artificiais (ruído gaussiano suavizado); as
Positive recebem um traço escuro aleatório. A pasta recebe o arquivo
SYNTHETIC.txt, que faz a interface marcar as execuções como SINTÉTICAS.
Resultados obtidos com estes dados NÃO devem ser usados no relatório.
"""
import argparse
import os

import cv2
import numpy as np


def synthetic_image(seed, crack, size=227):
    rng = np.random.RandomState(seed)
    g = rng.normal(170, 18, (size, size)).clip(0, 255).astype(np.uint8)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    if crack:
        pts = np.cumsum(rng.randint(-3, 4, (size, 2)), axis=0) + size // 2
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            cv2.line(g, (int(x0), int(y0)), (int(x1), int(y1)), 40, 2)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def make(out, n, seed=0):
    for cls, crack in (("Positive", True), ("Negative", False)):
        os.makedirs(os.path.join(out, cls), exist_ok=True)
        for i in range(n):
            img = synthetic_image(seed * 100000 + i * 2 + crack, crack)
            cv2.imwrite(os.path.join(out, cls, f"syn_{i:05d}.jpg"), img)
    with open(os.path.join(out, "SYNTHETIC.txt"), "w", encoding="utf-8") as f:
        f.write("Dataset sintético gerado por tools/make_synthetic_dataset.py. "
                "Não usar em resultados do relatório.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_sintetico")
    ap.add_argument("--n", type=int, default=50, help="imagens por classe")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.out, a.n, a.seed)
    print(f"{a.n} Positive + {a.n} Negative em {a.out}/ (SINTÉTICO)")
