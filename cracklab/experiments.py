"""
CrackLab — execução e histórico de experimentos.

O benchmark NÃO é reimplementado aqui: cada execução chama legacy/crack.py em
um processo separado (mesmo interpretador Python), com o Pool original.
Este módulo apenas:
  - valida o dataset;
  - cria a pasta da execução e grava config.json;
  - lança o processo, redirecionando a saída para run.log;
  - lê o progresso (progress.jsonl) e o estado final;
  - pede cancelamento (arquivo STOP, verificado pelo crack.py entre métodos);
  - lista e carrega execuções anteriores.

Não depende de Streamlit.
"""
import glob
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRACK_PY = ROOT / "legacy" / "crack.py"
RUNS_DIR = ROOT / "results" / "runs"
SYNTHETIC_MARKER = "SYNTHETIC.txt"

_procs = {}                 # run_id -> Popen (só no processo do Streamlit atual)
_lock = threading.Lock()


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

def count_images(data_dir):
    """Conta imagens com os MESMOS padrões de list_images do crack.py."""
    counts = {}
    for cls in ("Positive", "Negative"):
        d = os.path.join(data_dir, cls)
        counts[cls] = len(glob.glob(os.path.join(d, "*.jp*g")) +
                          glob.glob(os.path.join(d, "*.png")))
    return counts


def validate_dataset(data_dir):
    """Retorna dict com ok, mensagem, contagens e se o dataset é sintético."""
    data_dir = str(data_dir or "").strip()
    if not data_dir:
        return {"ok": False, "message": "Informe o caminho do dataset.", "counts": {}}
    p = Path(data_dir).expanduser()
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    if not p.is_dir():
        return {"ok": False, "message": f"Pasta não encontrada: {p}", "counts": {}, "path": str(p)}
    counts = count_images(str(p))
    missing = [c for c, n in counts.items() if n == 0]
    synthetic = (p / SYNTHETIC_MARKER).exists()
    if missing:
        return {"ok": False, "path": str(p), "counts": counts, "synthetic": synthetic,
                "message": "Sem imagens em: " + ", ".join(f"{c}/" for c in missing)
                           + " (aceitos: .jpg, .jpeg, .png)."}
    return {"ok": True, "path": str(p), "counts": counts, "synthetic": synthetic,
            "message": "Dataset válido."}


# ----------------------------------------------------------------------------
# Lançamento
# ----------------------------------------------------------------------------

def _versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("cv2", "numpy", "sklearn", "streamlit"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def build_command(cfg, run_dir):
    cmd = [sys.executable, "-u", str(CRACK_PY),
           "--data", cfg["data"],
           "--methods", *cfg["methods"],
           "--n-per-class", str(cfg["n_per_class"]),
           "--size", str(cfg["size"]),
           "--repeats", str(cfg["repeats"]),
           "--workers", str(cfg["workers"]),
           "--seed", str(cfg["seed"]),
           "--out", str(run_dir),
           "--extra-metrics",
           "--progress-file", str(Path(run_dir) / "progress.jsonl"),
           "--stop-file", str(Path(run_dir) / "STOP")]
    if cfg.get("gc_seed") is not None:
        cmd += ["--gc-seed", str(cfg["gc_seed"])]
    if cfg.get("debug_pcrm"):
        cmd.append("--debug-pcrm")
    return cmd


def start_run(cfg):
    """
    cfg: data, methods, n_per_class, size, repeats, workers, seed,
         gc_seed (int ou None), debug_pcrm (bool), note (str).
    Retorna run_id. Levanta ValueError se o dataset for inválido.
    """
    v = validate_dataset(cfg["data"])
    if not v["ok"]:
        raise ValueError(v["message"])
    cfg = dict(cfg, data=v["path"])
    if not cfg["methods"]:
        raise ValueError("Selecione ao menos um método.")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / run_id
    k = 1
    while run_dir.exists():
        k += 1
        run_dir = RUNS_DIR / f"{run_id}-{k}"
    run_id = run_dir.name
    run_dir.mkdir(parents=True)

    cmd = build_command(cfg, run_dir)
    config = {
        "run_id": run_id,
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": {"path": v["path"], "counts": v["counts"],
                    "synthetic": v["synthetic"]},
        "params": {k2: cfg[k2] for k2 in ("methods", "n_per_class", "size", "repeats",
                                          "workers", "seed", "gc_seed", "debug_pcrm")},
        "note": cfg.get("note", ""),
        "command": cmd,
        "versions": _versions(),
        "classification_note": "Métricas de classificação Positive vs Negative (1-NN, "
                               "2-fold); não são métricas de segmentação por pixel.",
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    log = open(run_dir / "run.log", "w", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                            env=env)
    with _lock:
        _procs[run_id] = proc

    def _wait():
        rc = proc.wait()
        log.close()
        (run_dir / "exit.json").write_text(
            json.dumps({"returncode": rc, "ended": datetime.now().isoformat(timespec="seconds")}),
            encoding="utf-8")

    threading.Thread(target=_wait, daemon=True).start()
    return run_id


def request_stop(run_id):
    """Cancelamento seguro: o crack.py para antes do próximo método."""
    (RUNS_DIR / run_id / "STOP").write_text("stop", encoding="utf-8")


# ----------------------------------------------------------------------------
# Leitura de estado e resultados
# ----------------------------------------------------------------------------

def _read_jsonl(path):
    events = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass          # linha sendo escrita
    except FileNotFoundError:
        pass
    return events


def _is_alive(run_id):
    with _lock:
        p = _procs.get(run_id)
    return p is not None and p.poll() is None


def run_status(run_id):
    """
    Estado: 'em execução', 'concluída', 'cancelada', 'falhou' ou 'interrompida'.
    Inclui progresso do método atual e lista de métodos concluídos.
    """
    run_dir = RUNS_DIR / run_id
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    events = _read_jsonl(run_dir / "progress.jsonl")
    exit_info = None
    if (run_dir / "exit.json").exists():
        exit_info = json.loads((run_dir / "exit.json").read_text(encoding="utf-8"))

    done_methods = [e["method"] for e in events if e["event"] == "method_done"]
    current, cur_done, cur_total = None, 0, 0
    for e in events:
        if e["event"] == "method_start":
            current, cur_done, cur_total = e["method"], 0, e["n_images"]
        elif e["event"] == "progress":
            cur_done, cur_total = e["done"], e["total"]
        elif e["event"] == "method_done":
            current = None
    last = events[-1]["event"] if events else None

    alive = _is_alive(run_id)
    if last == "finished":
        state = "concluída"
    elif last == "cancelled":
        state = "cancelada"
    elif alive:
        state = "em execução"
    elif exit_info is not None and exit_info["returncode"] != 0:
        state = "falhou"
    elif exit_info is None and not alive:
        state = "interrompida"     # app reiniciado durante a execução, por exemplo
    else:
        state = "falhou"

    total_methods = len(cfg["params"]["methods"])
    started = events[0]["time"] if events else None
    return {
        "run_id": run_id, "state": state, "config": cfg,
        "methods_done": done_methods, "total_methods": total_methods,
        "current_method": current, "current_done": cur_done, "current_total": cur_total,
        "stop_requested": (run_dir / "STOP").exists(),
        "elapsed_s": (time.time() - started) if (started and state == "em execução") else None,
        "returncode": exit_info["returncode"] if exit_info else None,
    }


def log_tail(run_id, n=40):
    p = RUNS_DIR / run_id / "run.log"
    if not p.exists():
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def list_runs():
    if not RUNS_DIR.exists():
        return []
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if (d / "config.json").exists():
            try:
                out.append(run_status(d.name))
            except Exception:
                continue
    return out


def active_run():
    for r in list_runs():
        if r["state"] == "em execução":
            return r
    return None


def load_results(run_id):
    """DataFrames e caminhos dos arquivos de uma execução (os que existirem)."""
    import pandas as pd
    run_dir = RUNS_DIR / run_id
    res = {"dir": run_dir}
    for key, name in (("results", "results.csv"), ("summary", "summary_extended.csv"),
                      ("per_repeat", "classification_per_repeat.csv")):
        f = run_dir / name
        res[key] = pd.read_csv(f) if f.exists() and f.stat().st_size else None
    res["panels"] = {p.stem.removeprefix("example_"): p
                     for p in sorted(run_dir.glob("example_*.png"))}
    diag = run_dir / "pcrm_diagnostics"
    res["pcrm_diagnostics"] = sorted(p for p in diag.iterdir() if p.is_dir()) \
        if diag.exists() else []
    return res
