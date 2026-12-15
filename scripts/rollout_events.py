#!/usr/bin/env python
"""Event-aligned, smoothed analysis of the step logs written by scripts/rollout_log.py (no simulation, takes seconds).

    python scripts/rollout_events.py /work/ai3_test_train/rollout_log/anticipation /work/ai3_test_train/rollout_log/dropout

Why: the raw step-to-step change of the prosthesis command is dominated by a fast oscillation (~0.3 per step on the [-1, 1] scale), which hides
a slower, purposeful reaction. Here the command is smoothed (moving average, --smooth steps = 0.17 s for 5) and averaged around EVENTS:
  * terrain event   = a new height difference enters the preview (the range of the five preview heights rises by >= --rise per step; both in the units of the logged observation, 1 unit = 0.1 m, so the default 0.01 is 1 mm)
  * dropout event   = at least --burst of the 40 sensor channels are missing at the same step
For every event the smoothed command is taken from -10 to +40 steps, the mean of the 10 steps before the event is subtracted, and the absolute
deviation is averaged over events. Reported per controller (mean (SD) over training seeds): the deviation in the EARLY window (+0..+15 steps,
0-0.5 s) and the LATE window (+16..+40) and, as a control, the same numbers for the same number of events placed at random times in the same
episodes. 'excess' = event deviation minus control deviation; it is > 0 only if the command moves systematically around the events.
It describes behaviour; it does not prove a mechanism. The training seed is the unit.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse  # noqa: E402
import glob  # noqa: E402

PRE, POST = 10, 40
EARLY, LATE = (0, 15), (16, 40)


def smooth(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def event_steps(ep_data, kind, rise, burst, refractory=15):
    """Indices (inside one episode) where an event starts; events closer than `refractory` steps to the previous one are dropped."""
    if kind == "terrain":
        r = ep_data[:, 4]
        cond = np.r_[False, np.diff(r) >= rise]
    else:
        cond = ep_data[:, 3] >= burst
    out, last = [], -10**9
    for i in np.where(cond)[0]:
        if i - last >= refractory:
            out.append(int(i))
            last = int(i)
    return out


def deviations(ep_data, idx, w):
    cmd = smooth(ep_data[:, 2], w)
    rows = []
    for i in idx:
        if i - PRE < 0 or i + POST >= len(cmd):
            continue
        seg = cmd[i - PRE : i + POST + 1]
        rows.append(np.abs(seg - seg[:PRE].mean()))
    return rows  # each: PRE + POST + 1 values, index PRE = the event step


def run_metrics(data, kind, rise, burst, w, rng):
    ep = data[:, 0]
    ev_dev, ctl_dev = [], []
    for e in np.unique(ep):
        d = data[ep == e]
        idx = event_steps(d, kind, rise, burst)
        ev_dev += deviations(d, idx, w)
        if idx:  # control: the same number of events at random times of the same episode
            cand = np.arange(PRE, len(d) - POST - 1)
            if len(cand) >= len(idx):
                ctl_dev += deviations(d, sorted(rng.choice(cand, size=len(idx), replace=False)), w)
    if len(ev_dev) < 10 or len(ctl_dev) < 10:
        return None
    ev, ct = np.mean(ev_dev, axis=0), np.mean(ctl_dev, axis=0)
    seg = lambda a, win: float(a[PRE + win[0] : PRE + win[1] + 1].mean())  # noqa: E731
    return dict(n_events=len(ev_dev), early=seg(ev, EARLY), late=seg(ev, LATE), early_ctl=seg(ct, EARLY), late_ctl=seg(ct, LATE),
                early_excess=seg(ev, EARLY) - seg(ct, EARLY), late_excess=seg(ev, LATE) - seg(ct, LATE))


def analyze(folder, kind, rise, burst, w):
    from rollout_log import merge_terrain_seeds

    meta = json.load(open(os.path.join(folder, "runs.json")))
    rng = np.random.default_rng(0)
    per_run = []
    for run, info in meta.items():
        paths = sorted(glob.glob(os.path.join(folder, f"{run}_ts*.csv")))
        if not paths:
            continue
        m = run_metrics(merge_terrain_seeds(paths), kind, rise, burst, w, rng)
        if m:
            per_run.append(dict(run=run, controller=info["controller"], seed=info["seed"], **m))
    if not per_run:
        return f"{folder} [{kind}]: too few events"
    keys = ["n_events", "early", "early_ctl", "early_excess", "late", "late_ctl", "late_excess"]
    with open(os.path.join(folder, f"events_{kind}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["run", "controller", "seed"] + keys)
        wr.writeheader()
        wr.writerows(per_run)
    lines = [f"{folder} | events: {kind} | smooth {w} steps | mean (SD) over training seeds"]
    for c in sorted({r["controller"] for r in per_run}):
        rs = [r for r in per_run if r["controller"] == c]
        lines.append(f"  {c} (n={len(rs)} runs)")
        for k in keys:
            v = np.array([r[k] for r in rs], float)
            lines.append(f"    {k:<14} {v.mean():9.4f} ({v.std(ddof=1) if len(v) > 1 else float('nan'):7.4f})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--rise", type=float, default=0.01, help="terrain event: rise of the preview height range per step, in units of 0.1 m (the preview observation is normalised by 0.1 m); 0.01 = 1 mm")
    ap.add_argument("--burst", type=int, default=4, help="dropout event: number of missing channels at one step")
    a = ap.parse_args()
    out = []
    for f in a.folders:
        for kind in ("terrain", "dropout"):
            out.append(analyze(f, kind, a.rise, a.burst, a.smooth))
    text = "\n\n".join(out)
    print(text)
    open(os.path.join(a.folders[0], "events_summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
