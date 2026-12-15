#!/usr/bin/env python
"""Signals of one successful trial over time (report Fig. 'signals'): preview height spread, missing sensor channels and prosthesis command
for C1 and C2, from the per-step rollout logs of the dropout-only policies (results/mechanism/rollout_log/dropout).

    python scripts/make_signal_figure.py [--out results/figures/final/fig_signals.png]

Selection rule (fixed before looking at the plot): seed 1 of each controller (the seed closest to the median of the four policies' mean
episode length, ties to the lower seed); the first terrain seed / episode in which both controllers walked all 1000 steps without falling
(terrain seed 3, episode 1). The 4 s window starts at 10 s.
"""
import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOG = os.path.join(ROOT, "results", "mechanism", "rollout_log", "dropout")
RUNS = {"C1": "stage2_P2_mlp_s1_fR_20261025-154255", "C2": "stage2_P2_gru_s1_fR_20261025-154351"}
TS, EP, T0, T1, HZ = 3, 1, 300, 420, 30.0
COL = {"C1": "#1f6fb4", "C2": "#d9622b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures", "final", "fig_signals.png"))
    out = ap.parse_args().out
    fig, ax = plt.subplots(3, 2, figsize=(7.1, 3.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.5], hspace=0.12, wspace=0.14))
    for j, c in enumerate(("C1", "C2")):
        d = pd.read_csv(os.path.join(LOG, f"{RUNS[c]}_ts{TS}.csv"))
        d = d[d.episode == EP]
        assert d.fell.max() == 0 and len(d) == 1000, "chosen episode must be a full-length trial"
        m = (d.t >= T0) & (d.t < T1)
        t = d.t.values / HZ
        ax[0, j].plot(t[m], d.roughness_ahead.values[m] * 100, color="#555", lw=1.1)
        ax[1, j].bar(t[m], d.n_dropped.values[m], width=1 / HZ, color="#888")
        ax[2, j].plot(t[m], d.command.values[m], color=COL[c], lw=1.1)
        ax[0, j].set_title({"C1": "C1 (feed-forward)", "C2": "C2 (with GRU)"}[c], fontsize=8)
        ax[0, j].set_ylim(0, 45)
        ax[1, j].set_ylim(0, 10)
        ax[2, j].set_ylim(-1.1, 1.1)
        ax[2, j].set_xlabel("time [s]", fontsize=8)
        for a in ax[:, j]:
            a.tick_params(labelsize=7)
            a.grid(alpha=0.25, lw=0.4)
    ax[0, 0].set_ylabel("preview height\nspread [cm]", fontsize=7)
    ax[1, 0].set_ylabel("missing sensor\nchannels", fontsize=7)
    ax[2, 0].set_ylabel("ankle torque\ncommand [-1, 1]", fontsize=7)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
