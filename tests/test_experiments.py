"""Fluxo completo do módulo de experimentos (processo separado + histórico)."""
import time

import pytest

from cracklab import experiments


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


def wait(run_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = experiments.run_status(run_id)
        if st["state"] != "em execução" and st["returncode"] is not None:
            return st
        time.sleep(0.2)
    raise TimeoutError


def test_validate_dataset(syn_dataset, tmp_path):
    v = experiments.validate_dataset(str(syn_dataset))
    assert v["ok"] and v["synthetic"] and v["counts"] == {"Positive": 12, "Negative": 12}
    assert not experiments.validate_dataset(str(tmp_path / "nao_existe"))["ok"]
    (tmp_path / "vazio" / "Positive").mkdir(parents=True)
    assert not experiments.validate_dataset(str(tmp_path / "vazio"))["ok"]


def test_full_run_and_history(syn_dataset, runs_dir):
    rid = experiments.start_run({
        "data": str(syn_dataset), "methods": ["otsu", "pcrm", "grabcut_otsu"],
        "n_per_class": 12, "size": 64, "repeats": 2, "workers": 2, "seed": 0,
        "gc_seed": 0, "debug_pcrm": True, "note": "teste sintético"})
    st = wait(rid)
    assert st["state"] == "concluída", experiments.log_tail(rid)
    assert st["config"]["dataset"]["synthetic"] is True
    assert "--gc-seed" in st["config"]["command"]
    res = experiments.load_results(rid)
    assert list(res["summary"]["method"]) == ["otsu", "pcrm", "grabcut_otsu"]
    assert len(res["per_repeat"]) == 6
    assert set(res["panels"]) == {"otsu", "pcrm", "grabcut_otsu"}
    assert len(res["pcrm_diagnostics"]) == 4
    assert [r["run_id"] for r in experiments.list_runs()] == [rid]
    assert (runs_dir / rid / "run.log").read_text().strip()


def test_invalid_start_raises(tmp_path, runs_dir):
    with pytest.raises(ValueError):
        experiments.start_run({"data": str(tmp_path / "x"), "methods": ["otsu"],
                               "n_per_class": 1, "size": 64, "repeats": 1, "workers": 1,
                               "seed": 0, "gc_seed": None})
