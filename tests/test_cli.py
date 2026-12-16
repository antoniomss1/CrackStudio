"""
Compatibilidade do CLI e reprodutibilidade do GrabCut, com dataset SINTÉTICO.
Compara o legacy/crack.py modificado com a referência congelada.
"""
import csv
import json
import pathlib
import re
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "reference" / "crack_v1_reference.py"
NEW = ROOT / "legacy" / "crack.py"
DETERMINISTIC = ["baseline", "otsu", "otsu_median", "morph1", "morph3", "morph3_bin",
                 "pcrm", "pcrm_adapted"]


def run(script, data, out, methods, *extra, workers=2):
    r = subprocess.run([sys.executable, str(script), "--data", str(data), "--n-per-class", "12",
                        "--workers", str(workers), "--out", str(out), "--methods", *methods,
                        *extra], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def strip_times(text):
    return re.sub(r"\(\s*[\d.]+s\)|\s+[\d.]+\s*$", "", text, flags=re.M)


def test_default_cli_identical_to_reference(syn_dataset, tmp_path):
    out_ref = run(REF, syn_dataset, tmp_path / "ref", DETERMINISTIC)
    out_new = run(NEW, syn_dataset, tmp_path / "new", DETERMINISTIC)
    # mesmos arquivos
    assert sorted(p.name for p in (tmp_path / "ref").iterdir()) == \
           sorted(p.name for p in (tmp_path / "new").iterdir())
    # mesmo CSV (exceto o tempo, que varia entre execuções)
    a, b = read_csv(tmp_path / "ref" / "results.csv"), read_csv(tmp_path / "new" / "results.csv")
    assert list(a[0]) == list(b[0])
    for ra, rb in zip(a, b):
        ra.pop("extract_time_s"), rb.pop("extract_time_s")
        assert ra == rb
    # mesmos painéis, byte a byte
    for png in (tmp_path / "ref").glob("example_*.png"):
        assert png.read_bytes() == (tmp_path / "new" / png.name).read_bytes(), png.name
    # mesma saída de terminal, a menos dos tempos
    norm = lambda t, d: strip_times(t.replace(str(tmp_path / d), "<OUT>"))
    assert norm(out_ref, "ref") == norm(out_new, "new")


def test_list_methods_unchanged():
    a = subprocess.run([sys.executable, str(REF), "--list-methods"], capture_output=True, text=True)
    b = subprocess.run([sys.executable, str(NEW), "--list-methods"], capture_output=True, text=True)
    assert a.stdout == b.stdout


def test_gc_seed_reproducible_across_workers(syn_dataset, tmp_path):
    gm = ["grabcut_otsu", "grabcut_sure", "grabcut_blackhat"]
    run(NEW, syn_dataset, tmp_path / "w1", gm, "--gc-seed", "0", workers=1)
    run(NEW, syn_dataset, tmp_path / "w3", gm, "--gc-seed", "0", workers=3)
    a, b = read_csv(tmp_path / "w1" / "results.csv"), read_csv(tmp_path / "w3" / "results.csv")
    for ra, rb in zip(a, b):
        ra.pop("extract_time_s"), rb.pop("extract_time_s")
        assert ra == rb
    for png in (tmp_path / "w1").glob("example_*.png"):
        assert png.read_bytes() == (tmp_path / "w3" / png.name).read_bytes()


def test_benchmark_seed_matches_individual_processing(syn_dataset):
    """Com a mesma semente, o benchmark e a página de processamento concordam."""
    import importlib.util
    from cracklab import registry
    spec = importlib.util.spec_from_file_location("crack_cli", NEW)
    crack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crack)
    paths, _ = crack.list_images(str(syn_dataset), 4, 0)
    for p in paths:
        vec, _ = crack.extract_timed(("grabcut_sure", p, 64, 5))
        ind = registry.run_preset(crack.imread(p), "grabcut_sure", seed=5).output
        ind = cv2.resize(ind, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1)
        assert np.array_equal(vec, ind)


def test_extra_metrics_files_consistent(syn_dataset, tmp_path):
    out = tmp_path / "x"
    run(NEW, syn_dataset, out, ["otsu", "pcrm", "grabcut_otsu"], "--extra-metrics",
        "--gc-seed", "0", "--repeats", "3", "--progress-file", str(tmp_path / "p.jsonl"))
    res = {r["method"]: r for r in read_csv(out / "results.csv")}
    summ = read_csv(out / "summary_extended.csv")
    per = read_csv(out / "classification_per_repeat.csv")
    assert [r["method"] for r in summ] == ["otsu", "pcrm", "grabcut_otsu"]
    for r in summ:
        # acurácia do resumo == acurácia do CSV original
        assert float(r["accuracy_mean_%"]) == float(res[r["method"]]["accuracy_mean_%"])
        rows = [q for q in per if q["method"] == r["method"]]
        assert len(rows) == 3
        for q in rows:
            assert sum(int(q[k]) for k in ("tn", "fp", "fn", "tp")) == 24
        f1 = [float(q["f1_%"]) for q in rows]
        assert np.isclose(float(r["f1_mean_%"]), np.mean(f1))
        assert np.isclose(float(r["f1_std_%"]), np.std(f1))
        assert float(r["algo_time_per_image_mean_ms"]) > 0
    events = [json.loads(l) for l in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "finished"
    assert any(e["event"] == "progress" and e["done"] == 24 for e in events)


def test_stop_file_cancels_between_methods(syn_dataset, tmp_path):
    out, prog, stop = tmp_path / "c", tmp_path / "p.jsonl", tmp_path / "STOP"

    def watcher():
        while True:
            if prog.exists() and '"method_done"' in prog.read_text():
                stop.write_text("stop")
                return
            time.sleep(0.02)

    threading.Thread(target=watcher, daemon=True).start()
    run(NEW, syn_dataset, out, ["grabcut_otsu", "grabcut_sure", "grabcut_blackhat",
                                "grabcut_rect"], "--extra-metrics", "--progress-file",
        str(prog), "--stop-file", str(stop))
    done = [r["method"] for r in read_csv(out / "results.csv")]
    assert 1 <= len(done) < 4                       # parou entre métodos
    assert done == ["grabcut_otsu", "grabcut_sure", "grabcut_blackhat", "grabcut_rect"][:len(done)]
    last = json.loads(prog.read_text().splitlines()[-1])
    assert last["event"] == "cancelled" and last["completed"] == done
