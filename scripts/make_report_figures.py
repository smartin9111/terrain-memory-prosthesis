#!/usr/bin/env python
"""Final report figures, drawn from the evaluation tables in results/ (nothing is typed in by hand except results/analysis/learning_curve_points.csv).

    python scripts/make_report_figures.py [--results results] [--out results/figures/final]

fig_memory_effect  steps survived by sensor level N0/N1/N2 x preview x controller: bars = mean over training seeds, bar whiskers = SD, dots = single seeds
fig_range_factors  (a) preview range (b) one sensor imperfection at a time; dots = single seeds
fig_learning       training reward at 25/50/75/100 % of the 10 M steps (points from results/analysis/learning_curve_points.csv)
fig_system         rendered frame of the simulation + information flow (frame: results/figures/source/system_frame.png)
fig_stage1         Stage-1 checks (torque sensitivity, terrain calibration)
fig_mechanism      hold-last repair and rollout summaries (dots = single policies)
fig_forest         pooled effects (results/analysis/factorial_results.csv, run scripts/pooled_analysis.py first) and the robustness checks
Value of one run = mean steps survived on random 6 cm terrain at the last checkpoint (same definition as scripts/pooled_analysis.py).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pooled_analysis import CTRL, load_tree, seed_values  # noqa: E402

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "font.family": "serif"})
BLUE, ORANGE = "#0072B2", "#D55E00"
RNG = np.random.default_rng(3)


def dots(ax, x, vals, color, w=.05):
    ax.scatter(x + RNG.uniform(-w, w, len(vals)), vals, s=5, color=color, edgecolor="black", lw=.3, zorder=4)


def fig_memory(main, out):
    g = seed_values(main)
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    w = .2
    for i, L in enumerate(["N0", "N1", "N2"]):
        for j, (p, c) in enumerate([("P1", "C1"), ("P1", "C2"), ("P2", "C1"), ("P2", "C2")]):
            v = g[(g.lvl == L) & (g.cond == p) & (g.ctrl == c)].v.values
            x = i + (j - 1.5) * w
            col, c2 = (BLUE if p == "P1" else ORANGE), c == "C2"
            ax.bar(x, v.mean(), w * .92, color=col, alpha=.85 if c2 else .4, hatch="//" if c2 else "", edgecolor="white", lw=.4)
            ax.errorbar(x, v.mean(), v.std(ddof=1), color="black", capsize=1.8, lw=.7)
            dots(ax, x, v, col)
            ax.text(x, 8, str(len(v)), ha="center", fontsize=5.5, color="white" if c2 else "black")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["N0 (clean)", "N1", "N2"])
    ax.set_ylabel("steps survived (of 1000)")
    ax.set_ylim(0, 850)
    ax.legend(handles=[Patch(color=BLUE, alpha=.4, label="C1, no preview"), Patch(color=BLUE, alpha=.85, hatch="//", label="C2, no preview"),
                       Patch(color=ORANGE, alpha=.4, label="C1, preview"), Patch(color=ORANGE, alpha=.85, hatch="//", label="C2, preview")],
              frameon=False, ncol=2, loc="upper right", columnspacing=.8, handlelength=1.2)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_memory_effect.png"), dpi=300)
    plt.close(fig)


def fig_range_factors(main, exp, out):
    gm, ge = seed_values(main), seed_values(exp)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    labels = ["none", "0.2", "0.4", "0.6", "0.8", "1.0"]
    for c, ls, mk, off in (("C1", "-", "o", -.06), ("C2", "--", "s", .06)):
        groups = [gm[(gm.lvl == "N1") & (gm.cond == "P1") & (gm.ctrl == c)].v.values]
        groups += [ge[(ge.grp == f"hz{k}_{'mlp' if c == 'C1' else 'gru'}")].v.values for k in (1, 2, 3, 4)]
        groups += [gm[(gm.lvl == "N1") & (gm.cond == "P2") & (gm.ctrl == c)].v.values]
        m = [v.mean() for v in groups]
        sd = [v.std(ddof=1) for v in groups]
        ax.errorbar(np.arange(6) + off, m, sd, color=ORANGE, ls=ls, marker=mk, ms=3.5, capsize=2, lw=1, label=c, mfc="white" if c == "C2" else ORANGE, zorder=3)
        for k, v in enumerate(groups):
            ax.scatter(k + off + RNG.uniform(-.03, .03, len(v)), v, s=4, color=ORANGE, alpha=.45, zorder=2, lw=0)
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels)
    ax.set_xlabel("preview range [m] (points up to this distance)")
    ax.set_ylabel("steps survived (of 1000)")
    ax.set_title("(a) Preview range, noise level N1", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax = axs[1]
    cond = ["clean", "noise only", "delay only", "dropout only", "all three (N2)"]
    tags = [None, "fN", "fD", "fR", None]
    w = .36
    for k, (c, hat) in enumerate((("C1", ""), ("C2", "//"))):
        for i, t in enumerate(tags):
            if t is None:
                lv = "N0" if i == 0 else "N2"
                v = gm[(gm.lvl == lv) & (gm.cond == "P2") & (gm.ctrl == c)].v.values
            else:
                v = ge[ge.grp == f"{t}_{'mlp' if c == 'C1' else 'gru'}"].v.values
            x = i + (k - .5) * w
            ax.bar(x, v.mean(), w * .94, color=ORANGE, alpha=.4 if k == 0 else .85, hatch=hat, edgecolor="white", lw=.4, label=c if i == 0 else None)
            ax.errorbar(x, v.mean(), v.std(ddof=1), fmt="none", color="black", capsize=2, lw=.7)
            dots(ax, x, v, ORANGE, w=.07)
    ax.set_xticks(range(5))
    ax.set_xticklabels(cond, fontsize=6.3)
    ax.set_ylabel("steps survived (of 1000)")
    ax.set_ylim(0, 860)
    ax.set_title("(b) One sensor imperfection at a time, with preview", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_range_factors.png"), dpi=300)
    plt.close(fig)


def fig_learning(points, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.2))
    xs = [2.5, 5, 7.5, 10]
    for ax, (lvl, d) in zip(axs, points.groupby("level")):
        for k, (g, dd) in enumerate(d.groupby("group", sort=False)):
            dd = dd.sort_values("steps_m")
            col, c2 = (BLUE if "P1" in g else ORANGE), "C2" in g
            ax.errorbar(np.array(xs) + (k - 1.5) * .12, dd.mean_reward, dd.sd, color=col, ls="--" if c2 else "-", marker="s" if c2 else "o", ms=3.2, capsize=1.8, lw=1,
                        mfc="white" if c2 else col, label=g)
        ax.set_xticks(xs)
        ax.set_xticklabels(["2.5", "5", "7.5", "10"])
        ax.set_xlabel("training steps [millions]")
        ax.set_ylabel("training reward per episode")
        ax.set_title(f"({'a' if lvl == 'N1' else 'b'}) Noise level {lvl}", loc="left")
    axs[0].legend(frameon=False, loc="lower right", ncol=2, columnspacing=.8)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_learning.png"), dpi=300)
    plt.close(fig)


def fig_forest(res, out):
    fa = pd.read_csv(os.path.join(res, "analysis", "factorial_results.csv"))
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    rows = [(r.test.replace(", all 6 cells", ""), r.effect, r.ci_lo, r.ci_hi, r.p_holm) for r in fa.itertuples()]
    ys = np.arange(len(rows))[::-1]
    for y, (name, e, lo, hi, ph) in zip(ys, rows):
        col = ORANGE if name.startswith("preview") else BLUE
        ax.plot([lo, hi], [y, y], color=col, lw=1.2)
        ax.plot(e, y, "o", color=col, ms=3.5)
        ax.text(hi + 4, y, f"{ph:.2g}" if ph >= 1e-4 else "<1e-4", va="center", fontsize=5.8)
    ax.axvline(0, color="black", lw=.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0].replace(" (N2 minus N0)", " (N2$-$N0)").replace(" (P2 minus P1)", " (P2$-$P1)") for r in rows], fontsize=6)
    ax.set_xlabel("effect, steps (95 % CI); label = Holm $p$")
    ax.set_xlim(-130, 190)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_forest.png"), dpi=300)
    plt.close(fig)


def fig_stage1(res, out):
    sens = pd.read_csv(os.path.join(res, "stage1", "eval_final", "02", "02_sensitivity.csv"))
    sc = sens[sens.kind.isin(["none", "zero", "scale"])].copy()
    sc["scale"] = np.where(sc.kind == "none", 1.0, np.where(sc.kind == "zero", 0.0, sc.value))
    sc = sc.sort_values("scale")
    ter = pd.read_csv(os.path.join(res, "stage1", "eval_final", "03a", "03a_summary.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75))
    ax = axs[0]
    ax.errorbar(sc.scale, 100 * sc.fall_rate, [100 * (sc.fall_rate - sc.fall_ci_lo).clip(lower=0), 100 * (sc.fall_ci_hi - sc.fall_rate).clip(lower=0)], color=BLUE, marker="o", ms=3, capsize=1.5, lw=1)
    ax.set_xlabel("command scale")
    ax.set_ylabel("fall rate [%]")
    ax.set_title("(a) Torque sensitivity", loc="left", fontsize=6.5)
    ax = axs[1]
    r = ter[ter.kind.isin(["flat", "random"])].sort_values("amplitude")
    r = r[r.amplitude <= 0.1]
    ax.errorbar(100 * r.amplitude, 100 * r.fall_rate, [100 * (r.fall_rate - r.fall_ci_lo).clip(lower=0), 100 * (r.fall_ci_hi - r.fall_rate).clip(lower=0)], color=ORANGE, marker="o", ms=3, capsize=1.5, lw=1)
    ax.set_xlabel("terrain amplitude [cm]")
    ax.set_title("(b) Terrain difficulty", loc="left", fontsize=6.5)
    for a in axs:
        a.set_ylim(-3, 105)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_stage1.png"), dpi=300)
    plt.close(fig)


def fig_mechanism(res, out):
    hl = pd.read_csv(os.path.join(res, "mechanism", "hold_last", "hold_last_summary.csv"))
    runs = []
    for mode in ("none", "flag", "hidden"):
        d = pd.read_csv(os.path.join(res, "mechanism", "hold_last", mode, "stage2_eval.csv"))
        d = d[(d.terrain_kind == "random") & (d.amplitude == .06)]
        g = d.groupby(["controller", "run"]).mean_steps.mean().reset_index()
        g["mode"] = mode
        runs.append(g)
    g = pd.concat(runs)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]
    w = .36
    for k, (c, col, hat) in enumerate((("mlp", ORANGE, ""), ("gru", ORANGE, "//"))):
        for i, mode in enumerate(("none", "flag", "hidden")):
            v = g[(g.controller == c) & (g["mode"] == mode)].mean_steps.values
            x = i + (k - .5) * w
            ax.bar(x, v.mean(), w * .94, color=col, alpha=.4 if k == 0 else .85, hatch=hat, edgecolor="white", lw=.4, label=("C1" if c == "mlp" else "C2") if i == 0 else None)
            ax.errorbar(x, v.mean(), v.std(ddof=1), fmt="none", color="black", capsize=2, lw=.7)
            dots(ax, x, v, ORANGE, w=.07)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["as trained", "hold, bit 0", "hold, bit 1"], fontsize=6.3)
    ax.set_ylabel("steps survived")
    ax.set_title("(a) Hold-last repair, dropout-only policies", loc="left", fontsize=6.5)
    ax.set_ylim(0, 960)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6)
    ev = pd.read_csv(os.path.join(res, "mechanism", "rollout_log", "anticipation", "events_terrain.csv"))
    ax = axs[1]
    for k, (c, hat) in enumerate((("mlp", ""), ("gru", "//"))):
        e = ev[ev.controller == c]
        for i, col in enumerate(("early_excess", "late_excess")):
            x = i + (k - .5) * w
            ax.bar(x, e[col].mean(), w * .94, color=ORANGE, alpha=.4 if k == 0 else .85, hatch=hat, edgecolor="white", lw=.4)
            ax.errorbar(x, e[col].mean(), e[col].std(ddof=1), fmt="none", color="black", capsize=2, lw=.7)
            dots(ax, x, e[col].values, ORANGE, w=.07)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["early", "late"])
    ax.set_ylabel("command excess over control")
    ax.set_title("(b) Terrain events, N1, preview", loc="left", fontsize=6.5)
    an = pd.read_csv(os.path.join(res, "mechanism", "rollout_log", "dropout", "analysis.csv"))
    ax = axs[2]
    for k, (c, hat) in enumerate((("mlp", ""), ("gru", "//"))):
        e = an[an.controller == c]
        for i, col in enumerate(("change_drop0", "change_drop1_2", "change_drop3plus")):
            x = i + (k - .5) * w
            ax.bar(x, e[col].mean(), w * .94, color=ORANGE, alpha=.4 if k == 0 else .85, hatch=hat, edgecolor="white", lw=.4)
            ax.errorbar(x, e[col].mean(), e[col].std(ddof=1), fmt="none", color="black", capsize=2, lw=.7)
            dots(ax, x, e[col].values, ORANGE, w=.07)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0", "1-2", "3+"])
    ax.set_xlabel("missing channels")
    ax.set_ylabel("abs. command change")
    ax.set_title("(c) Dropout events", loc="left", fontsize=6.5)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(out, "fig_mechanism.png"), dpi=300)
    plt.close(fig)


def fig_system(res, out):
    """Rendered frame of the simulation (C1 policy, random 6 cm terrain, results/figures/source/system_frame.png) plus the information flow."""
    from matplotlib.patches import FancyBboxPatch
    img = plt.imread(os.path.join(res, "figures", "source", "system_frame.png"))
    fig = plt.figure(figsize=(7.1, 2.75))
    ax = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    ax.imshow(img)
    ax.axis("off")
    ax.annotate("simulated human\n(18 muscles, frozen policy)", xy=(318, 140), xytext=(375, 60), fontsize=6.3, color="white", arrowprops=dict(arrowstyle="-|>", color="white", lw=.8))
    ax.annotate("powered ankle\nprosthesis", xy=(252, 360), xytext=(18, 292), fontsize=6.3, color="white", arrowprops=dict(arrowstyle="-|>", color="white", lw=.8))
    xs = 305 + np.array([.2, .4, .6, .8, 1.0]) * 168
    ax.plot(xs, [384, 386, 388, 390, 392], "o", ms=3.2, color="#F0E442", mec="black", mew=.4)
    ax.annotate("terrain preview: 5 heights,\n0.2-1.0 m ahead (schematic)", xy=(xs[2], 384), xytext=(300, 452), fontsize=6.3, color="#F0E442", ha="center", arrowprops=dict(arrowstyle="-|>", color="#F0E442", lw=.8))
    ax.annotate("", xy=(520, 300), xytext=(430, 300), arrowprops=dict(arrowstyle="-|>", color="white", lw=1))
    ax.text(475, 285, "walking", fontsize=6.3, color="white", ha="center")
    ax = fig.add_axes([0.44, 0.02, 0.55, 0.96])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, t, fc, fs=6.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#333333", lw=.6))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arr(x0, y0, x1, y1, t=None, dx=0, dy=.2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=.7))
        if t:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, t, fontsize=5.6, ha="center", color="#333333")

    box(0.2, 8.0, 3.6, 1.7, "Human policy\n(frozen)\nmuscle excitations", "#e8e8e8")
    box(0.2, 4.4, 3.6, 2.4, "Prosthesis controller\nC1: MLP\nC2: MLP + GRU (16 frames)", "#fbe3d0")
    box(0.2, 0.2, 5.0, 2.3, "Observation of the controller\nproprioception: 22 values + validity\n(noise, delay, dropout: N0-N2)\nterrain preview: 5 clean heights (P2)", "#e4efdd")
    box(6.0, 4.4, 3.8, 2.4, "MuJoCo / MyoAssist\nmusculoskeletal model,\npowered ankle, terrain", "#d8e6f3")
    box(6.0, 8.0, 3.8, 1.7, "Critic (training only):\nclean state + clean preview", "#ececec")
    arr(3.8, 8.85, 6.0, 6.8, "excitation", dx=-.7, dy=.7)
    arr(3.8, 5.6, 6.0, 5.6, "ankle torque", dy=.2)
    arr(7.9, 6.8, 7.9, 7.95, "state", dx=.55, dy=-.15)
    ax.plot([7.9, 7.9], [4.4, 1.35], color="#333333", lw=.7)
    arr(7.9, 1.35, 5.25, 1.35, "sensor data", dx=.1, dy=.25)
    arr(2.0, 2.55, 2.0, 4.35)
    fig.savefig(os.path.join(out, "fig_system.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--results", default=os.path.join(root, "results"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "figures", "final")
    os.makedirs(out, exist_ok=True)
    main_d = load_tree(os.path.join(a.results, "stage2_eval", "eval_noise_r", "*", "stage2_eval.csv"))
    exp_d = load_tree(os.path.join(a.results, "stage2_eval", "eval_exp", "*", "stage2_eval.csv"))
    fig_memory(main_d, out)
    fig_range_factors(main_d, exp_d, out)
    fig_learning(pd.read_csv(os.path.join(a.results, "analysis", "learning_curve_points.csv")), out)
    if os.path.exists(os.path.join(a.results, "analysis", "factorial_results.csv")):
        fig_forest(a.results, out)
    fig_stage1(a.results, out)
    fig_system(a.results, out)
    fig_mechanism(a.results, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
