#!/usr/bin/env python
"""Step-by-step log of the prosthesis command, for two mechanism questions (no training, existing checkpoints).

    python scripts/rollout_log.py --runs "rl_train/results/stage2_P2_*_nP_*" --tag anticipation --out rollout_log --workers 2 --episodes 5
    python scripts/rollout_log.py --runs "rl_train/results/stage2_P2_*_fR_*" --tag dropout     --out rollout_log --workers 2 --episodes 5
    python scripts/rollout_log.py --analyze rollout_log/anticipation  rollout_log/dropout      # only the analysis of existing logs

Every run is evaluated (last checkpoint, random terrain of --amp, held-out terrain seeds, deterministic policy) and, for every control step,
the following is stored in <out>/<tag>/<run>.csv: episode, t, command (prosthesis torque command, normalised [-1, 1]), n_dropped (number of
the 40 sensor channels whose sample is missing at this step; an unbiased proxy for the 22 channels the actor reads, because dropout is drawn
independently per channel), roughness_ahead (max - min of the five preview observation values, which are heights in units of 0.1 m, so 1.0 = 10 cm; 0 for P1 runs), fell (1 in the last row of a fallen episode).

Analysis (<out>/<tag>/analysis.txt and .csv), per controller, descriptive, the training seed is the unit:
  * command_mean_abs, command_mean_abs_change: how large and how jumpy the command is.
  * dropout response: mean |change of the command| at steps with 0 / 1-2 / 3+ dropped channels, and the relative increase of the
    jumpiness at 3+ dropped channels against 0 (a smaller increase = a calmer response to missing samples).
  * anticipation: the same quantities for the lowest and highest third of 'roughness_ahead', and the lagged correlation
    corr(rise of roughness_ahead at t, |change of the command| at t+lag) for lags 0..30 steps (0..1 s); 'rise' = a new height difference
    enters the preview. A controller that prepares for terrain before the foot reaches it should react at a positive lag and with a larger
    correlation than a controller that only reacts to the body; the comparison C1 versus C2 (both with preview) is what matters.
This describes behaviour; it does not by itself prove a mechanism.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilots"))
import common  # noqa: E402

EXTENT, RES = 160.0, 640
LAGS = list(range(0, 31))
FIELDS = ["episode", "t", "command", "n_dropped", "roughness_ahead", "fell"]


def log_task(task: dict) -> dict:
    """Worker (top level, picklable): one run, one terrain seed, `episodes` episodes, step-wise log written to task['csv']."""
    from terrain_memory_prosthesis.common.obs_layout import ObsLayout
    from terrain_memory_prosthesis.environment.myoassist import device_actuator_ids, init, load_config, load_model, make_eval_env
    from terrain_memory_prosthesis.evaluation.rollout import seeded_rng

    init(task.get("root"))
    for k in [k for k in os.environ if k == "MYO_PERCEPTION" or k.startswith(("MYO_PREVIEW_", "MYO_SENSOR_", "MYO_GRU_ABLATE", "MYO_HOLD_"))]:
        del os.environ[k]
    os.environ.update({k: str(v) for k, v in task["env"].items()})
    cfg = load_config(task["config"])
    cfg.env_params.terrain = task["terrain"]
    env = make_eval_env(cfg, task["max_steps"], None)
    model = load_model(task["checkpoint"])
    dev = device_actuator_ids(env)
    lay = ObsLayout(n_percept=int(task["n_percept"]), n_hist=0)
    v0, v1 = lay.sensor_validity_range
    p0, p1 = lay.percept_range
    rows = []
    for ep in range(task["episodes"]):
        with seeded_rng(ep):
            obs, _ = env.reset()
        for t in range(task["max_steps"]):
            a, _ = model.predict(obs, deterministic=True)
            obs, _r, terminated, truncated, _i = env.step(a)
            o = np.asarray(obs, dtype=float)
            heights = o[p0:p1]
            rows.append([ep, t, float(np.mean(np.asarray(a)[dev])) if dev else 0.0, int(np.sum(o[v0:v1] < 0.5)),
                         float(heights.max() - heights.min()) if heights.size else 0.0, int(terminated)])
            if terminated or truncated:
                break
    env.close()
    with open(task["csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    return {"csv": task["csv"], "rows": len(rows)}


def merge_terrain_seeds(paths):
    """Concatenate the logs of one run (one file per terrain seed) with unique episode numbers."""
    out, off = [], 0
    for p in paths:
        a = np.genfromtxt(p, delimiter=",", names=True)
        a = np.atleast_1d(a)
        out.append(np.column_stack([a["episode"] + off, a["t"], a["command"], a["n_dropped"], a["roughness_ahead"], a["fell"]]))
        off += int(a["episode"].max()) + 1
    return np.vstack(out)


def run_metrics(data):
    """Behaviour metrics of one trained run from its step log (columns FIELDS). Changes are taken inside episodes only."""
    ep, cmd, nd, rough = data[:, 0], data[:, 2], data[:, 3], data[:, 4]
    same = np.r_[False, ep[1:] == ep[:-1]]
    dcmd = np.where(same, np.abs(np.r_[0.0, np.diff(cmd)]), np.nan)
    m = dict(command_mean_abs=float(np.mean(np.abs(cmd))), command_mean_abs_change=float(np.nanmean(dcmd)))
    for name, sel in (("drop0", nd == 0), ("drop1_2", (nd >= 1) & (nd <= 2)), ("drop3plus", nd >= 3)):
        v = dcmd[sel & same]
        m[f"change_{name}"] = float(np.mean(v)) if v.size >= 20 else float("nan")
    m["dropout_jump_increase"] = (m["change_drop3plus"] / m["change_drop0"] - 1.0) if np.isfinite(m["change_drop3plus"]) and m["change_drop0"] > 0 else float("nan")
    if np.nanmax(rough) > 0:
        lo, hi = np.quantile(rough, [1 / 3, 2 / 3])
        for name, sel in (("rough_low", rough <= lo), ("rough_high", rough >= hi)):
            v = dcmd[sel & same]
            m[f"change_{name}"] = float(np.mean(v)) if v.size >= 20 else float("nan")
        # lagged correlation: the RISE of the roughness ahead at t (a new feature enters the preview) against the command change `lag`
        # steps later, inside episodes
        rise = np.where(same, np.maximum(0.0, np.r_[0.0, np.diff(rough)]), 0.0)
        for lag in LAGS:
            x, y = [], []
            for e in np.unique(ep):
                idx = np.where(ep == e)[0]
                if len(idx) <= lag + 1:
                    continue
                x.append(rise[idx][: len(idx) - lag])
                y.append(dcmd[idx][lag:])
            x, y = np.concatenate(x), np.concatenate(y)
            ok = np.isfinite(y)
            m[f"corr_lag{lag}"] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 50 and x[ok].std() > 0 and y[ok].std() > 0 else float("nan")
        corr = np.array([m[f"corr_lag{l}"] for l in LAGS])
        m["best_lag"] = int(LAGS[int(np.nanargmax(corr))]) if np.isfinite(corr).any() else -1
    return m


def analyze(folder):
    """Reads <folder>/<run>_ts*.csv, writes <folder>/analysis.txt / .csv (per run and per controller)."""
    meta = json.load(open(os.path.join(folder, "runs.json")))
    per_run = []
    for run, info in meta.items():
        paths = sorted(glob.glob(os.path.join(folder, f"{run}_ts*.csv")))
        if not paths:
            continue
        per_run.append(dict(run=run, controller=info["controller"], seed=info["seed"], **run_metrics(merge_terrain_seeds(paths))))
    if not per_run:
        raise SystemExit(f"no logs in {folder}")
    keys = [k for k in per_run[0] if k not in ("run", "controller", "seed")]
    with open(os.path.join(folder, "analysis.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "controller", "seed"] + keys)
        w.writeheader()
        w.writerows(per_run)
    lines = [f"{folder}: mean (SD) over training seeds; one value per run"]
    for c in sorted({r["controller"] for r in per_run}):
        rs = [r for r in per_run if r["controller"] == c]
        lines.append(f"\n{c} (n={len(rs)} runs)")
        for k in keys:
            v = np.array([r[k] for r in rs], float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            if k.startswith("corr_lag") and k not in ("corr_lag0", "corr_lag5", "corr_lag10", "corr_lag20", "corr_lag30"):
                continue
            lines.append(f"  {k:<26} {v.mean():8.3f} ({v.std(ddof=1) if v.size > 1 else float('nan'):6.3f})")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(folder, "analysis.txt"), "w").write(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[], help="Stage-2 session folders (globs allowed)")
    ap.add_argument("--tag", default="log")
    ap.add_argument("--analyze", nargs="+", default=None, help="only analyse existing log folders")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--amp", type=float, default=0.06)
    ap.add_argument("--terrain-seeds", default="1,2,3")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="rollout_log")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    if a.analyze:
        for d in a.analyze:
            analyze(d)
        return
    root = common.init(a.root)
    out = os.path.join(common.out_dir(a.out, "rollout_log"), a.tag)
    os.makedirs(out, exist_ok=True)
    meta, tasks = {}, []
    for pat in a.runs:
        for p in sorted(glob.glob(common.resolve(pat))):
            ip = os.path.join(p, "stage2_info.json")
            cks = common.list_checkpoints(p)
            if not os.path.isfile(ip) or not cks:
                continue
            info = json.load(open(ip))
            label = os.path.basename(p)
            meta[label] = dict(controller=info["args"].get("controller", "mlp"), seed=info["args"].get("seed", 0), cond=info["args"]["cond"])
            for ts in [int(x) for x in a.terrain_seeds.split(",")]:
                tasks.append(dict(config=os.path.join(p, "session_config.json"), checkpoint=cks[-1][1], episodes=a.episodes, max_steps=a.max_steps,
                                  terrain=common.terrain_spec("random", a.amp, ts, extent=EXTENT, resolution=RES), root=root,
                                  env=dict(info.get("perception_env") or {}), n_percept=5 if info["args"]["cond"] == "P2" else 0,
                                  csv=os.path.join(out, f"{label}_ts{ts}.csv")))
    if not tasks:
        raise SystemExit("no runs found")
    json.dump(meta, open(os.path.join(out, "runs.json"), "w"), indent=1)
    print(f"{len(tasks)} tasks", flush=True)
    common.run_parallel(tasks, workers=a.workers, fn=log_task, root=root)
    analyze(out)


if __name__ == "__main__":
    main()
