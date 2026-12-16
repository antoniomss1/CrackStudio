"""Métricas de classificação acrescentadas ao legacy/crack.py."""
import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("crack_legacy_m", ROOT / "legacy" / "crack.py")
crack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crack)


def test_metrics_hand_example():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    m = crack.classification_metrics(y_true, y_pred)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 5)
    assert np.isclose(m["precision"], 3 / 4)
    assert np.isclose(m["recall"], 3 / 4)
    assert np.isclose(m["f1"], 0.75)
    assert np.isclose(m["accuracy"], 0.8)


def test_metrics_zero_division():
    m = crack.classification_metrics([1, 0, 1], [0, 0, 0])
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == 3


def test_predictions_match_two_fold_accuracy():
    rng = np.random.RandomState(0)
    for n in (20, 21, 64):
        X = rng.rand(n, 30).astype(np.float32)
        y = np.array([1] * (n // 2) + [0] * (n - n // 2))
        for seed in range(4):
            y_pred, acc = crack.two_fold_predictions(X, y, seed)
            assert acc == crack.two_fold_accuracy(X, y, seed)   # idêntica, não aproximada
            assert set(np.unique(y_pred)) <= {0, 1}              # toda imagem foi testada
            m = crack.classification_metrics(y, y_pred)
            assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == n
