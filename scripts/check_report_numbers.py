#!/usr/bin/env python
"""Recompute the numbers quoted in the report from results/ and compare them with the values printed in the report text and tables.

    python scripts/check_report_numbers.py      # exit code 1 if any quoted number deviates by more than its tolerance

The quoted values below were typed from the report (main.tex); `tol` is the rounding of the printed number. Run scripts/pooled_analysis.py first
(it writes results/analysis/*), the other numbers are recomputed here from results/stage2_eval, results/gru_ablation and results/mechanism.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pooled_analysis as pa  # noqa: E402

R = os.path.join(os.path.dirname(HERE), "results")
rows = []


def chk(name, reported, value, tol):
    rows.append((name, reported, float(value), abs(float(value) - reported) <= tol))


main = pa.load_tree(os.path.join(R, "stage2_eval", "eval_noise_r", "*", "stage2_eval.csv"))
exp = pa.load_tree(os.path.join(R, "stage2_eval", "eval_exp", "*", "stage2_eval.csv"))
c = pa.cells_of(pa.seed_values(main))
g = pa.seed_values(exp)
f = lambda t: g[g.grp == t].v.values

# Table main: mean (SD)
for (l, p, k), (m, sd) in {("N0", "P1", "C1"): (534.0, 106.5), ("N0", "P1", "C2"): (613.1, 39.3), ("N0", "P2", "C1"): (700.5, 35.7), ("N0", "P2", "C2"): (670.3, 20.3),
                           ("N1", "P1", "C1"): (448.5, 42.6), ("N1", "P1", "C2"): (492.6, 35.7), ("N1", "P2", "C1"): (613.6, 37.7), ("N1", "P2", "C2"): (625.4, 70.8),
                           ("N2", "P1", "C1"): (342.1, 11.3), ("N2", "P1", "C2"): (385.4, 45.4), ("N2", "P2", "C1"): (411.2, 35.4), ("N2", "P2", "C2"): (461.3, 33.0)}.items():
    chk(f"main {l}/{p}/{k} mean", m, c[l, p, k].mean(), .06)
    chk(f"main {l}/{p}/{k} SD", sd, c[l, p, k].std(ddof=1), .06)
# range, faults, GRU settings
for t, (m, sd) in {"hz1_mlp": (510.1, 65.3), "hz2_mlp": (525.6, 73.1), "hz3_mlp": (548.9, 30.9), "hz4_mlp": (613.5, 48.7), "hz1_gru": (507.4, 23.9), "hz2_gru": (566.5, 49.7),
                   "hz3_gru": (642.9, 71.9), "hz4_gru": (631.7, 65.5), "fN_mlp": (565.9, 78.1), "fD_mlp": (497.9, 71.9), "fR_mlp": (518.2, 8.5), "fN_gru": (647.0, 81.8),
                   "fD_gru": (561.2, 39.0), "fR_gru": (668.7, 35.5), "g8_32_gru": (633.9, 48.6), "g32_32_gru": (635.0, 29.6), "g16_16_gru": (694.9, 62.9), "g16_64_gru": (667.2, 100.5)}.items():
    chk(f"{t} mean", m, f(t).mean(), .06)
    chk(f"{t} SD", sd, f(t).std(ddof=1), .06)
# key contrasts (exact tests) and window ablation
kc = pd.read_csv(os.path.join(R, "analysis", "key_contrasts.csv")).set_index("contrast")
for name, eff, p, holm in [("Preview, C1, N1 (P2-P1)", 165.1, .002, .008), ("Preview, C2, N1 (P2-P1)", 132.8, .008, .018), ("Preview, C1, N2 (P2-P1)", 69.1, .006, .018),
                           ("Preview, C2, N2 (P2-P1)", 75.9, .008, .018), ("Memory with preview, N0 (C2-C1)", -30.3, .2, .4), ("Memory with preview, N1 (C2-C1)", 11.9, .677, .677),
                           ("Memory with preview, N2 (C2-C1)", 50.1, .013, .038), ("Preview range 0.6 m, C2 (vs none)", 150.3, .029, .114), ("Preview range 1.0 m, C1 (vs none)", 165.1, .002, .010),
                           ("Memory, dropout only (C2-C1)", 150.5, .029, .086), ("C1, all three (N2) vs clean", -289.3, .002, .008)]:
    r = kc.loc[name]
    chk(f"{name} effect", eff, r.effect, .06)
    chk(f"{name} p", p, r.p_exact, .0006)
    chk(f"{name} Holm", holm, r.p_holm, .0006)
wa = pd.read_csv(os.path.join(R, "analysis", "window_ablation_paired.csv")).set_index("window")
for w, ch, p, h in [("shuffle", -167, .023, .070), ("zero", -119, .023, .070), ("repeat", -21, .69, .69)]:
    chk(f"window {w} change", ch, wa.loc[w, "change"], .6)
    chk(f"window {w} p", p, wa.loc[w, "p_signflip"], .005)
    chk(f"window {w} Holm", h, wa.loc[w, "p_holm"], .005)
# pooled tests
fa = pd.read_csv(os.path.join(R, "analysis", "factorial_results.csv")).set_index("test")
for t, e, lo, hi, ph in [("memory, all 6 cells", 33.0, 12, 56, .037), ("memory x preview (P2 minus P1)", -45.0, -90, -1, .21), ("memory x noise (N2 minus N0)", 22.2, -38, 75, .59),
                         ("preview, all 6 cells", 111.1, 90, 134, 0)]:
    r = fa.loc[t]
    chk(f"pooled {t} effect", e, r.effect, .06)
    chk(f"pooled {t} CI low", lo, r.ci_lo, 1)
    chk(f"pooled {t} CI high", hi, r.ci_hi, 1)
    chk(f"pooled {t} Holm", ph, r.p_holm, .005)
# N1-N2 preview-cell pooled contrast (+31.0, p 0.076)
c1 = np.concatenate([c["N1", "P2", "C1"], c["N2", "P2", "C1"]])
cells = {(l, "P2", k): c[l, "P2", k] for l in ("N1", "N2") for k in ("C1", "C2")}
o, p = pa.memory_p({(l, p_, k): c[l, p_, k] for l in pa.LV for p_ in pa.PR for k in pa.CT}, np.random.default_rng(1), 200000, pres=["P2"], lvls=["N1", "N2"])
chk("pooled N1+N2 preview cells effect", 31.0, o, .06)
chk("pooled N1+N2 preview cells p", .076, p, .004)
# equivalence
eq = pd.read_csv(os.path.join(R, "analysis", "equivalence_results.csv"))
for claim, m, pv in [("window K=8 (vs K=16)", 75, .045), ("window K=32 (vs K=16)", 75, .024), ("hidden 16 (vs 32)", 75, .45), ("hidden 64 (vs 32)", 75, .29),
                     ("memory, clean sensors, preview", 75, .042), ("memory, mild imperfection, preview", 75, .024)]:
    chk(f"TOST {claim} +-{m}", pv, eq[(eq.claim == claim) & (eq.margin == m)].p_tost.iloc[0], .003)
# noise budget
nb = open(os.path.join(R, "analysis", "noise_budget.txt")).read()
for key, val in [("(SD 81 steps)", 81), ("(SD 14 steps)", 14), ("evaluation noise at k=3: 92%", 92), ("4 seeds per group:   116", 116), ("8 seeds per group:    74", 74), ("16 seeds per group:    50", 50)]:
    chk(f"noise budget '{key}'", 1, int(key in nb or key.replace('  ', ' ') in " ".join(nb.split()) or " ".join(key.split()) in " ".join(nb.split())), 0)
# sensitivity / checkpoints
se = pd.read_csv(os.path.join(R, "analysis", "sensitivity_results.csv")).set_index("analysis")
for name, e, tol in [("steps 6cm, P1 only (3 cells)", 55.5, .6), ("steps 6cm, P2 only (3 cells)", 10.6, .6), ("fall rate 6cm (negative = fewer falls with memory)", -.059, .0006),
                     ("steps 6cm, seeds 0-3 only (balanced)", 39.4, .06), ("steps 6cm, dropping the lowest N0/P1/C1 seed", 24.9, .06)]:
    chk(f"sensitivity {name}", e, se.loc[name, "effect"], tol)
ck = pd.read_csv(os.path.join(R, "analysis", "checkpoint_sweep_memory.csv")).set_index("ckpt_steps")
chk("checkpoint 2.8M effect", 34.1, ck.loc[2801664, "effect"], .06)
chk("checkpoint last effect", 32.1, ck.loc[10010624, "effect"], .06)
# hold-last, rollout
for mode, k, m, sd in [("none", "mlp", 568.6, 45.8), ("flag", "mlp", 586.9, 54.2), ("hidden", "mlp", 606.1, 77.4), ("none", "gru", 745.9, 28.5), ("flag", "gru", 703.3, 38.8), ("hidden", "gru", 743.8, 55.7)]:
    d = pd.read_csv(os.path.join(R, "mechanism", "hold_last", mode, "stage2_eval.csv"))
    v = d[(d.terrain_kind == "random") & (d.amplitude == .06) & (d.controller == k)].groupby("run").mean_steps.mean().values
    chk(f"hold {mode} {k} mean", m, v.mean(), .06)
    chk(f"hold {mode} {k} SD", sd, v.std(ddof=1), .06)
an = pd.read_csv(os.path.join(R, "mechanism", "rollout_log", "dropout", "analysis.csv"))
for k, a_, b_, c_, d_ in [("mlp", .406, .403, .409, .402), ("gru", .386, .388, .388, .382)]:
    x = an[an.controller == k]
    for col, val in [("command_mean_abs_change", a_), ("change_drop0", b_), ("change_drop1_2", c_), ("change_drop3plus", d_)]:
        chk(f"dropout rollout {k} {col}", val, x[col].mean(), .0006)
ev = pd.read_csv(os.path.join(R, "mechanism", "rollout_log", "anticipation", "events_terrain.csv"))
for k, early, late in [("mlp", .0318, .0030), ("gru", .0334, .0050)]:
    x = ev[ev.controller == k]
    chk(f"terrain events {k} early excess", early, x.early_excess.mean(), .00006)
    chk(f"terrain events {k} late excess", late, x.late_excess.mean(), .00006)
# interaction statements and variance shares quoted in the discussion
for l, v in (("N0", 79), ("N1", 44), ("N2", 43)):
    chk(f"memory without preview {l}", v, c[l, "P1", "C2"].mean() - c[l, "P1", "C1"].mean(), .6)
mem = lambda l, p_: c[l, p_, "C2"].mean() - c[l, p_, "C1"].mean()
chk("memory x noise, averaged over P1 and P2 (+22)", 22, np.mean([mem("N2", p_) - mem("N0", p_) for p_ in ("P1", "P2")]), .6)
chk("SD C1/P1/N0 (106)", 106, c["N0", "P1", "C1"].std(ddof=1), .6)
d_ = main[(main.terrain_kind == "random") & (main.amplitude == .06)]
d_ = d_[d_.ckpt_steps == d_.groupby("run").ckpt_steps.transform("max")]
shares = []
for _, x in d_.groupby(["grp", "cond"]):
    X = x.pivot_table(index="run", columns="terrain_seed", values="mean_steps").values
    n, k = X.shape
    gm, rm, tm = X.mean(), X.mean(1, keepdims=True), X.mean(0, keepdims=True)
    mse = ((X - rm - tm + gm) ** 2).sum() / ((n - 1) * (k - 1))
    sv = (k * ((rm - gm) ** 2).sum() / (n - 1) - mse) / k
    shares.append((mse / k) / (max(sv, 0) + mse / k))
chk("mean of per-cell evaluation-noise shares (83%)", 83, 100 * np.mean(shares), .6)
chk("cells with negative seed variance share=100% (9 of 12)", 9, sum(sh > .999 for sh in shares), 0)
# secondary: distance C2-C1 at N2 with preview
dist = pa.cells_of(pa.seed_values(main, "mean_distance_m"))
chk("distance C2-C1 N2/P2", 2.3, dist["N2", "P2", "C2"].mean() - dist["N2", "P2", "C1"].mean(), .06)

bad = [r for r in rows if not r[3]]
for name, rep, val, ok in rows:
    print(f"{'ok ' if ok else 'BAD'} {name:62s} reported {rep:10.4g} recomputed {val:10.4g}")
print(f"\n{len(rows) - len(bad)} of {len(rows)} quoted numbers agree")
sys.exit(1 if bad else 0)
