"""The analysis parts of scripts/rollout_log.py and scripts/hold_last_eval.py on synthetic data (the env itself needs MuJoCo)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "pilots"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_log(path, rng, jumpy_under_dropout, lead, n_ep=4, n_t=300, p_event=0.07):
    """Command = smooth signal; with `jumpy_under_dropout` it gets extra jitter at steps with >= 3 dropped channels; with `lead` > 0 the
    command changes `lead` steps AFTER the roughness ahead rises (anticipation)."""
    rows = []
    for ep in range(n_ep):
        rough = np.clip(np.convolve(rng.random(n_t) < p_event, np.ones(8), "same"), 0, 1) * 0.05
        nd = rng.binomial(40, 0.05, n_t)
        cmd = 0.5 + 0.02 * np.roll(rough / 0.05, lead) + 0.002 * rng.standard_normal(n_t)
        if jumpy_under_dropout:
            cmd = cmd + (nd >= 3) * 0.05 * rng.standard_normal(n_t)
        for t in range(n_t):
            rows.append([ep, t, cmd[t], nd[t], rough[t], 0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "t", "command", "n_dropped", "roughness_ahead", "fell"])
        w.writerows(rows)


def test_rollout_log_analysis_detects_planted_effects(tmp_path):
    rl = _load("rollout_log")
    rng = np.random.default_rng(0)
    meta = {}
    for ctrl, jumpy in (("mlp", True), ("gru", False)):
        for s in range(3):
            run = f"run_{ctrl}_s{s}"
            meta[run] = dict(controller=ctrl, seed=s, cond="P2")
            for ts in (1, 2):
                _fake_log(tmp_path / f"{run}_ts{ts}.csv", rng, jumpy, lead=5)
    (tmp_path / "runs.json").write_text(json.dumps(meta))
    rl.analyze(str(tmp_path))
    rows = list(csv.DictReader(open(tmp_path / "analysis.csv")))
    mlp = np.mean([float(r["dropout_jump_increase"]) for r in rows if r["controller"] == "mlp"])
    gru = np.mean([float(r["dropout_jump_increase"]) for r in rows if r["controller"] == "gru"])
    assert mlp > 1.0 and abs(gru) < 0.5          # the planted jitter under dropout is found, its absence too
    calm = [r for r in rows if r["controller"] == "gru"]  # no dropout jitter masking the planted reaction
    assert all(int(r["best_lag"]) == 5 for r in calm) and all(float(r["corr_lag5"]) > 0.2 for r in calm)  # the planted 5-step lead
    assert (tmp_path / "analysis.txt").exists()


def test_hold_last_summary_and_tests(tmp_path):
    hl = _load("hold_last_eval")
    by_mode = {"none": {}, "flag": {}, "hidden": {}}
    for s in range(4):
        by_mode["none"][(f"m{s}", "mlp")] = 500.0 + 10 * s
        by_mode["flag"][(f"m{s}", "mlp")] = 640.0 + 10 * s   # C1 repaired by hold: planted +140
        by_mode["hidden"][(f"m{s}", "mlp")] = 650.0 + 10 * s
        for m, v in (("none", 670.0), ("flag", 668.0), ("hidden", 669.0)):
            by_mode[m][(f"g{s}", "gru")] = v + 10 * s
    hl.summarize(by_mode, str(tmp_path / "s"))
    text = (tmp_path / "s.txt").read_text()
    assert "change vs none:" in text and "+140.0" in text
    rows = {(r["controller"], r["mode"]): r for r in csv.DictReader(open(tmp_path / "s.csv"))}
    assert abs(float(rows[("mlp", "flag")]["delta_vs_none"]) - 140.0) < 1e-6
    assert abs(hl.sign_flip_p([1, 1, 1, 1]) - 2 / 16) < 1e-9
    assert abs(hl.perm_p([10, 11, 12, 13], [1, 2, 3, 4]) - 2 / 70) < 1e-9


def test_event_analysis_finds_a_planted_reaction_and_not_a_flat_command(tmp_path):
    ev = _load("rollout_events")
    rng = np.random.default_rng(1)
    meta = {}
    for ctrl, react in (("gru", True), ("mlp", False)):
        for s in range(3):
            run = f"run_{ctrl}_s{s}"
            meta[run] = dict(controller=ctrl, seed=s, cond="P2")
            for ts in (1, 2):
                path = tmp_path / f"{run}_ts{ts}.csv"
                _fake_log(path, rng, False, lead=5 if react else 0, n_ep=6, n_t=400, p_event=0.012)
                if not react:  # a controller whose command ignores the terrain: constant plus jitter
                    a = np.genfromtxt(path, delimiter=",", names=True)
                    rows = [[int(e), int(t), 0.5 + 0.02 * rng.standard_normal(), int(n), r, 0]
                            for e, t, n, r in zip(a["episode"], a["t"], a["n_dropped"], a["roughness_ahead"])]
                    with open(path, "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["episode", "t", "command", "n_dropped", "roughness_ahead", "fell"])
                        w.writerows(rows)
    (tmp_path / "runs.json").write_text(json.dumps(meta))
    text = ev.analyze(str(tmp_path), "terrain", rise=0.01, burst=4, w=3)
    rows = list(csv.DictReader(open(tmp_path / "events_terrain.csv")))
    gru = np.mean([float(r["early_excess"]) for r in rows if r["controller"] == "gru"])
    mlp = np.mean([float(r["early_excess"]) for r in rows if r["controller"] == "mlp"])
    assert gru > 0.005 and abs(mlp) < 0.003 and "excess" in text
