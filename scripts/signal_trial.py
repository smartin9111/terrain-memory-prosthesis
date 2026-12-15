#!/usr/bin/env python
"""Step-by-step signals of trained policies for the report's time-series figure (no training; existing final checkpoints).

    python scripts/signal_trial.py --runs <stage-2 run folder> [<folder> ...] --terrain-seed 3 --episodes 5 --out results/mechanism/signal_trial

For every run and episode the following is written to <out>/<run>_ts<seed>.csv (one row per control step, 30 Hz):
  episode, t, command (prosthesis torque command, [-1, 1]), ankle_clean / ankle_meas / ankle_valid (prosthetic ankle angle in rad: true value,
  the value the actor receives after noise, delay and dropout, and its validity flag), force_clean / force_meas (vertical force of the
  prosthetic foot in body weights, true and received), n_missing (missing channels of the 40), preview_spread_m (max - min of the five
  preview heights in metres), fell.
The observation layout is common/obs_layout.py: [clean proprioception 40 | received sensor values 40 | validity 40 | preview 5 | ...];
in the proprioception block index 1 is the prosthetic ankle angle and index 35 the prosthetic foot force (MyoAssist observation keys).
The preview values are normalised by 0.1 m (clean_preview.DEFAULT_SCALE), so the spread is multiplied by 0.1 to give metres.
Needs MyoAssist (see HOW_TO_RUN.md, level B); the policies must be in the MyoAssist results folder as in the original runs.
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

ANKLE, FORCE, PREVIEW_UNIT_M = 1, 35, 0.1
FIELDS = ["episode", "t", "command", "ankle_clean", "ankle_meas", "ankle_valid", "force_clean", "force_meas", "n_missing", "preview_spread_m", "fell"]


def trial_task(task: dict) -> dict:
    from terrain_memory_prosthesis.common.obs_layout import ObsLayout
    from terrain_memory_prosthesis.environment.myoassist import device_actuator_ids, init, load_config, load_model, make_eval_env

    init(task.get("root"))
    for k in [k for k in os.environ if k == "MYO_PERCEPTION" or k.startswith(("MYO_PREVIEW_", "MYO_SENSOR_", "MYO_GRU_ABLATE", "MYO_HOLD_"))]:
        del os.environ[k]
    os.environ.update({k: str(v) for k, v in task["env"].items()})
    cfg = load_config(task["config"])
    cfg.env_params.terrain = task["terrain"]
    env = make_eval_env(cfg, task["max_steps"], None)
    model = load_model(task["checkpoint"])
    dev = device_actuator_ids(env)
    lay = ObsLayout(n_percept=5, n_hist=0)
    (s0, _), (v0, _), (p0, p1) = lay.sensor_values_range, lay.sensor_validity_range, lay.percept_range
    rows = []
    for ep in range(task["episodes"]):
        with common.seeded_rng(ep):
            obs, _ = env.reset()
        for t in range(task["max_steps"]):
            a, _ = model.predict(obs, deterministic=True)
            obs, _r, terminated, truncated, _i = env.step(a)
            o = np.asarray(obs, dtype=float)
            h = o[p0:p1]
            rows.append([ep, t, float(np.mean(np.asarray(a)[dev])) if dev else 0.0, o[ANKLE], o[s0 + ANKLE], o[v0 + ANKLE], o[FORCE], o[s0 + FORCE],
                         int(np.sum(o[v0:v0 + 40] < 0.5)), float(h.max() - h.min()) * PREVIEW_UNIT_M, int(terminated)])
            if terminated or truncated:
                break
    env.close()
    with open(task["csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    return {"csv": task["csv"], "rows": len(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="Stage-2 session folders (globs allowed)")
    ap.add_argument("--terrain-seed", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--amp", type=float, default=0.06)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/mechanism/signal_trial")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    root = common.init(a.root)
    tasks = []
    for pat in a.runs:
        for p in sorted(glob.glob(pat if os.path.isabs(pat) else os.path.join(root, pat))):
            info = json.load(open(os.path.join(p, "stage2_info.json")))
            ck = common.list_checkpoints(p)[-1][1]
            tasks.append(dict(config=os.path.join(p, "session_config.json"), checkpoint=ck, episodes=a.episodes, max_steps=a.max_steps,
                              terrain=common.terrain_spec("random", a.amp, a.terrain_seed, extent=160.0, resolution=640), root=root,
                              env=dict(info.get("perception_env") or {}),
                              csv=os.path.join(out, f"{os.path.basename(p)}_ts{a.terrain_seed}.csv")))
    if not tasks:
        raise SystemExit("no runs found")
    common.run_parallel(tasks, workers=a.workers, fn=trial_task, root=root)


if __name__ == "__main__":
    main()
