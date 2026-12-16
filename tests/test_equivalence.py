"""
Garante que o CrackLab executa exatamente os algoritmos do crack.py original.
Execute:  python -m pytest -q
"""
import importlib.util
import pathlib

import cv2
import numpy as np
import pytest

from cracklab import algorithms, registry

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Referência congelada: o crack.py exatamente como foi entregue, antes dos
# acréscimos do CrackLab. Tanto cracklab.algorithms quanto legacy/crack.py
# devem continuar produzindo as mesmas saídas que ela.
spec = importlib.util.spec_from_file_location(
    "crack_original", ROOT / "tests" / "reference" / "crack_v1_reference.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

spec_l = importlib.util.spec_from_file_location("crack_legacy", ROOT / "legacy" / "crack.py")
legacy = importlib.util.module_from_spec(spec_l)
spec_l.loader.exec_module(legacy)


def synthetic(seed, size=227):
    """Textura de concreto sintética com uma rachadura escura."""
    rng = np.random.RandomState(seed)
    g = rng.normal(170, 18, (size, size)).clip(0, 255).astype(np.uint8)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    if seed % 2 == 0:
        pts = np.cumsum(rng.randint(-3, 4, (size, 2)), axis=0) + size // 2
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            cv2.line(g, (int(x0), int(y0)), (int(x1), int(y1)), 40, 2)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


IMAGES = [synthetic(s) for s in range(4)] + [np.full((64, 64, 3), 128, np.uint8)]


def test_same_method_names():
    assert list(algorithms.METHODS) == list(original.METHODS)
    assert set(registry.PRESETS) == set(original.METHODS)


@pytest.mark.parametrize("name", list(original.METHODS))
def test_outputs_identical(name):
    # O GrabCut usa o RNG global do OpenCV; fixamos a mesma semente antes de cada
    # chamada para comparar a LÓGICA (sem semente, nem o original é repetível).
    for img in IMAGES:
        cv2.setRNGSeed(7)
        ref = original.METHODS[name](img.copy())
        cv2.setRNGSeed(7)
        ours = algorithms.METHODS[name](img.copy())
        via_registry = registry.run_preset(img, name, seed=7).output
        assert np.array_equal(ref, ours), name
        assert np.array_equal(ref, via_registry), name


def test_input_not_modified():
    img = IMAGES[0]
    before = img.copy()
    for name in registry.PRESETS:
        registry.run_preset(img, name)
    assert np.array_equal(img, before)


def test_degenerate_grabcut_is_reported():
    flat = np.full((64, 64, 3), 128, np.uint8)
    r = registry.run(flat, "grabcut", {"init": "otsu"})
    assert r.grabcut_degenerate == 1


def test_seeded_run_is_repeatable():
    for name in ("grabcut_sure", "grabcut_blackhat"):
        outs = [registry.run_preset(IMAGES[1], name, seed=0).output for _ in range(3)]
        assert all(np.array_equal(outs[0], o) for o in outs[1:])


@pytest.mark.parametrize("name", ["pcrm", "pcrm_adapted"])
def test_pcrm_stages_match_original_diagnostics(name):
    """As etapas exibidas são as mesmas que o --debug-pcrm do original salva."""
    cfg = {"pcrm": dict(lane_filter=True, width_strategy="max", equalize=True,
                        potential_polarity="low", lane_threshold=150),
           "pcrm_adapted": dict(lane_filter=False, width_strategy="robust", equalize=False,
                                potential_polarity="high", lane_threshold=150)}[name]
    for img in IMAGES:
        seg, stages, meta = original._pcrm_process(img, **cfg)
        r = registry.run_preset(img, name)
        assert np.array_equal(seg, r.output)
        assert stages.keys() == r.stages.keys()
        assert all(np.array_equal(stages[k], r.stages[k]) for k in stages)
        assert meta == r.metadata


def test_pcrm_custom_params_match_original():
    img = IMAGES[0]
    kw = dict(lane_threshold=120, mean_ksize=5, valley_max=60, contrast_threshold=50,
              niblack_k=-0.3)
    assert np.array_equal(original.seg_pcrm(img, **kw),
                          registry.run(img, "pcrm", kw).output)
    kw2 = dict(mean_ksize=5, max_window=21, fallback_width=2, niblack_k=-0.1)
    assert np.array_equal(original.seg_pcrm_adapted(img, **kw2),
                          registry.run(img, "pcrm_adapted", kw2).output)


@pytest.mark.parametrize("name", list(original.METHODS))
def test_legacy_algorithms_unchanged(name):
    """Os acréscimos no legacy/crack.py não alteraram nenhum algoritmo."""
    assert list(legacy.METHODS) == list(original.METHODS)
    for img in IMAGES:
        cv2.setRNGSeed(3)
        a = original.METHODS[name](img.copy())
        cv2.setRNGSeed(3)
        b = legacy.METHODS[name](img.copy())
        assert np.array_equal(a, b)
