#!/usr/bin/env python
"""Hold-the-last-value baseline for dropout (test time only, no training).

    python scripts/hold_last_eval.py --runs "rl_train/results/stage2_P2_*_fR_*" --out hold_last --workers 2 --episodes 10

The trained controllers were trained with dropout = value 0 + validity bit 0. Here the SAME trained policies are evaluated with the
missing value repaired by the channel's last valid value (common/sensor_effects.py, env var MYO_HOLD_LAST):
    none   = as trained (zeros + validity bit)           <- reproduces the normal evaluation
    flag   = last valid value, validity bit still 0       <- the fault is repaired and still announced
    hidden = last valid value, validity bit 1             <- the fault is repaired and hidden
Question: is the GRU's advantage under dropout just the effect of a last-value repair, which a feed-forward controller could get for free?
If C1 under 'flag' or 'hidden' reaches the C2 level, the answer is yes. A policy that never saw such inputs may react badly to them, so a
negative result for C1 does NOT prove that a feed-forward controller TRAINED with a repair could not match C2 (that needs training).
Output: <out>/<mode>/stage2_eval.csv (same format as eval_stage2.py, last checkpoint, random terrain, held-out terrain seeds) and
<out>/hold_last_summary.txt / .csv: per controller and mode the mean (SD) over training seeds, the paired change against 'none' with an exact
sign-flip test over seeds, and C2 - C1 per mode with an exact permutation test (training seed = unit).
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilots"))
import common  # noqa: E402

EXTENT, RES = 160.0, 640


def per_run_steps(rows):
    """{run: (controller, mean steps survived over all episodes of that run)} from stage2_eval rows (equal n per row)."""
    acc = {}
    for r in rows:
        key = (r["run"], r["controller"])
        s, n = acc.get(key, (0.0, 0))
        acc[key] = (s + float(r["mean_steps"]) * int(r["n"]), n + int(r["n"]))
    return {k: s / n for k, (s, n) in acc.items()}


def sign_flip_p(d):
    """Exact two-sided sign-flip test on paired differences d (one per training seed)."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    cnt = tot = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        tot += 1
        cnt += abs((np.asarray(signs) * d).mean()) >= obs - 1e-12
    return cnt / tot


def perm_p(a, b):
    """Exact two-sided permutation test for the difference of means of two independent groups."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    allv, n = np.concatenate([a, b]), len(a)
    obs = abs(a.mean() - b.mean())
    cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), n):
        m = np.zeros(len(allv), bool)
        m[list(idx)] = True
        tot += 1
        cnt += abs(allv[m].mean() - allv[~m].mean()) >= obs - 1e-12
    return cnt / tot


def summarize(by_mode, out):
    """by_mode: {mode: {(run, controller): mean steps}}. Writes the text and csv summary."""
    modes = list(by_mode)
    ctrls = sorted({k[1] for m in by_mode.values() for k in m})
    lines, rows = [], []
    for c in ctrls:
        base = {k[0]: v for k, v in by_mode[modes[0]].items() if k[1] == c}
        for m in modes:
            cur = {k[0]: v for k, v in by_mode[m].items() if k[1] == c}
            vals = np.array(list(cur.values()))
            line = f"{c:>4} {m:>7}: n={len(vals)} mean {vals.mean():6.1f} (SD {vals.std(ddof=1) if len(vals) > 1 else float('nan'):5.1f})"
            row = dict(controller=c, mode=m, n=len(vals), mean=round(vals.mean(), 1), sd=round(vals.std(ddof=1), 1) if len(vals) > 1 else "", delta_vs_none="", p_vs_none="")
            if m != modes[0]:
                runs = sorted(set(cur) & set(base))
                d = [cur[r] - base[r] for r in runs]
                p = sign_flip_p(d)
                line += f"   change vs {modes[0]}: {np.mean(d):+6.1f} (paired, p={p:.3f})"
                row.update(delta_vs_none=round(float(np.mean(d)), 1), p_vs_none=round(p, 3))
            lines.append(line)
            rows.append(row)
    if len(ctrls) == 2:
        lines.append("")
        for m in modes:
            a = np.array([v for k, v in by_mode[m].items() if k[1] == ctrls[1]])
            b = np.array([v for k, v in by_mode[m].items() if k[1] == ctrls[0]])
            lines.append(f"{m:>7}: {ctrls[1]} - {ctrls[0]} = {a.mean() - b.mean():+6.1f}   (permutation p={perm_p(a, b):.3f}, {len(a)} vs {len(b)} seeds)")
    text = "\n".join(lines)
    print(text)
    with open(out + ".txt", "w") as f:
        f.write(text + "\n")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="Stage-2 session folders, C1 and C2 (globs allowed), e.g. the dropout-only (fR) runs")
    ap.add_argument("--modes", default="none,flag,hidden")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--amp", type=float, default=0.06)
    ap.add_argument("--terrain-seeds", default="1,2,3")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="hold_last")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    root = common.init(a.root)
    out = common.out_dir(a.out, "hold_last")
    runs = []
    for pat in a.runs:
        for p in sorted(glob.glob(common.resolve(pat))):
            if os.path.isfile(os.path.join(p, "stage2_info.json")):
                runs.append((os.path.basename(p), p, json.load(open(os.path.join(p, "stage2_info.json")))))
    if not runs:
        raise SystemExit("no runs found")
    seeds = [int(x) for x in a.terrain_seeds.split(",")]
    by_mode = {}
    for mode in a.modes.split(","):
        tasks = []
        for label, p, info in runs:
            cks = common.list_checkpoints(p)
            if not cks:
                continue
            steps, ck = cks[-1]
            for ts in seeds:
                env = dict(info.get("perception_env") or {})
                env["MYO_HOLD_LAST"] = "" if mode == "none" else mode
                tasks.append(dict(config=os.path.join(p, "session_config.json"), checkpoint=ck, episodes=a.episodes, max_steps=a.max_steps, seed0=0,
                                  terrain=common.terrain_spec("random", a.amp, ts, extent=EXTENT, resolution=RES), root=root, env=env,
                                  label=f"{label}_{mode}_{ts}",
                                  extra=dict(run=label, cond=info["args"]["cond"], controller=info["args"].get("controller", "mlp"),
                                             seed=info["args"].get("seed", 0), ckpt_steps=steps, terrain_kind="random", amplitude=a.amp,
                                             terrain_seed=ts, hold=mode)))
        print(f"mode {mode}: {len(tasks)} tasks", flush=True)
        rows = common.strip_episodes(common.run_parallel(tasks, workers=a.workers, root=root))
        d = os.path.join(out, mode)
        os.makedirs(d, exist_ok=True)
        common.save_rows(d, "stage2_eval", rows)
        by_mode[mode] = per_run_steps(rows)
    summarize(by_mode, os.path.join(out, "hold_last_summary"))


if __name__ == "__main__":
    main()
