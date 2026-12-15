#!/usr/bin/env python
"""Signals of successful trials over time (report Fig. 'signals'): preview height spread, prosthetic ankle angle (true and as received by the
actor after noise, delay and dropout, with the missing samples marked) and ankle torque command, for C1 and C2.

    python scripts/make_signal_figure.py [--out results/figures/final/fig_signals.png]

Data: results/mechanism/signal_trial/*.csv, written by scripts/signal_trial.py (N2 policies with preview, training seed 0 of each controller,
terrain seed 3, five episodes each). Selection rule, fixed before plotting: for each controller the first episode that ended without a fall
(C1: episode 0, 861 steps, ended by the end of the reference data; C2: episode 1, all 1000 steps); the 4 s window starts at 10 s.
The two controllers therefore walk different terrain; every panel shows its own signals.
"""
import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "results", "mechanism", "signal_trial")
HZ, T0, T1 = 30.0, 300, 420
COL = {"C1": "#1f6fb4", "C2": "#d9622b"}
PAT = {"C1": "stage2_P2_mlp_s0_nQ_*_ts3.csv", "C2": "stage2_P2_gru_s0_nQ_*_ts3.csv"}


def first_success(d):
    for ep, g in d.groupby("episode"):
        if g.fell.max() == 0:
            return g.reset_index(drop=True)
    raise SystemExit("no successful episode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures", "final", "fig_signals.png"))
    out = ap.parse_args().out
    fig, ax = plt.subplots(3, 2, figsize=(7.1, 3.7), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.3, 1.1], hspace=0.14, wspace=0.16))
    for j, c in enumerate(("C1", "C2")):
        d = first_success(pd.read_csv(glob.glob(os.path.join(LOG, PAT[c]))[0]))
        m = (d.t >= T0) & (d.t < T1)
        t = d.t.values[m] / HZ
        ax[0, j].plot(t, d.preview_spread_m.values[m] * 100, color="#555", lw=1.1)
        deg = 180.0 / np.pi
        ax[1, j].plot(t, d.ankle_clean.values[m] * deg, color="#999", lw=1.6)
        valid = d.ankle_valid.values[m] > 0.5
        recv = np.where(valid, d.ankle_meas.values[m] * deg, np.nan)
        ax[1, j].plot(t, recv, color=COL[c], lw=0.9)
        ax[1, j].plot(t[~valid], np.full((~valid).sum(), -36.0), "|", color="k", ms=5, mew=0.8)
        ax[2, j].plot(t, d.command.values[m], color=COL[c], lw=1.1)
        ax[0, j].set_title({"C1": "C1 (feed-forward)", "C2": "C2 (with GRU)"}[c], fontsize=8)
        ax[0, j].set_ylim(0, 5)
        ax[1, j].set_ylim(-40, 40)
        ax[2, j].set_ylim(-1.1, 1.1)
        ax[2, j].set_xlabel("time [s]", fontsize=8)
        for a in ax[:, j]:
            a.tick_params(labelsize=7)
            a.grid(alpha=0.25, lw=0.4)
    ax[0, 0].set_ylabel("preview height\nspread [cm]", fontsize=7)
    ax[1, 0].set_ylabel("ankle angle\n[deg]", fontsize=7)
    ax[2, 0].set_ylabel("torque command\n[-1, 1]", fontsize=7)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
