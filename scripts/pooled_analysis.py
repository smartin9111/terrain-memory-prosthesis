#!/usr/bin/env python
"""Pooled factorial analysis, robustness, equivalence tests and noise budget from the evaluation tables in results/ (no simulation).

    python scripts/pooled_analysis.py                  # reads results/, writes results/analysis/
    python scripts/pooled_analysis.py --permutations 20000   # quicker, p-values vary in the 3rd decimal

The unit is the TRAINING SEED. Value of a run = mean steps survived on random 6 cm terrain at the last checkpoint (mean over the held-out terrain
maps). Design: sensor level N0/N1/N2 x perception P1/P2 x controller C1/C2 (results/stage2_eval/eval_noise_r, 64 runs).

1. factorial_results.csv   PLANNED tests (written down before they were run, after the pairwise results were known): memory (C2-C1) main effect, memory x noise,
                           memory x preview; preview main effect, preview x noise. The statistic is the mean of the cell differences (equal cell weights);
                           p = Monte-Carlo permutation of the factor labels inside the cells of the other factors; 95 % bootstrap interval over seeds;
                           Holm within the memory family (3 tests) and the preview family (2 tests).
2. sensitivity_results.csv exploratory re-analysis of the pooled memory effect: other metric (fall rate), other terrains, subsets, one seed removed.
                           checkpoint_sweep_memory.csv: the same per checkpoint (seeds 0-3, results/checkpoint_sweep).
3. equivalence_results.csv two one-sided tests (Welch, margins +-50 and +-75 steps) for the 'no difference' claims (GRU window and hidden size, memory with preview).
4. noise_budget.txt        variance components (training seed vs evaluation) and the smallest detectable difference for 4/8/16/32 seeds per group.
"""
import argparse
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LV, PR, CT = ["N0", "N1", "N2"], ["P1", "P2"], ["C1", "C2"]
LEVEL = {"0": "N0", "P": "N1", "Q": "N2"}  # code names of the sensor levels -> report names
CTRL = {"mlp": "C1", "gru": "C2"}


def load_tree(pattern):
    """Concatenate all stage2_eval.csv files matching the pattern; the group folder name is kept in 'grp'."""
    frames = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f)
        d["grp"] = os.path.basename(os.path.dirname(f))
        frames.append(d)
    if not frames:
        raise SystemExit(f"no files for {pattern}")
    d = pd.concat(frames, ignore_index=True)
    d["lvl"] = d.grp.str.split("_").str[0].map(LEVEL).fillna("-")  # eval_exp groups have no sensor level in the name
    return d


def seed_values(d, metric="mean_steps", kind="random", amp=0.06, ckpt=None):
    """One value per training run: the metric averaged over the held-out terrain maps of that terrain family, at the last (or the given) checkpoint."""
    d = d[(d.terrain_kind == kind) & (d.amplitude == amp)]
    d = d[d.ckpt_steps == d.groupby("run").ckpt_steps.transform("max")] if ckpt is None else d[d.ckpt_steps == ckpt]
    g = d.groupby(["grp", "lvl", "cond", "controller", "run", "seed"]).agg(v=(metric, "mean")).reset_index()
    g["ctrl"] = g.controller.map(CTRL)
    return g


def cells_of(g):
    return {(l, p, c): g[(g.lvl == l) & (g.cond == p) & (g.ctrl == c)].v.values for l in LV for p in PR for c in CT}


# ---------------------------------------------------------------- planned factorial tests
def stat_memory(v, kind, lvls=LV, pres=PR):
    d = {(l, p): v[(l, p, "C2")].mean() - v[(l, p, "C1")].mean() for l in lvls for p in pres}
    if kind == "main":
        return np.mean(list(d.values()))
    if kind == "x_noise":
        return np.mean([d[("N2", p)] - d[("N0", p)] for p in pres])
    if kind == "x_preview":
        return np.mean([d[(l, "P2")] - d[(l, "P1")] for l in lvls])
    raise ValueError(kind)


def stat_preview(v, kind):
    d = {(l, c): v[(l, "P2", c)].mean() - v[(l, "P1", c)].mean() for l in LV for c in CT}
    if kind == "main":
        return np.mean(list(d.values()))
    if kind == "x_noise":
        return np.mean([d[("N2", c)] - d[("N0", c)] for c in CT])
    raise ValueError(kind)


def permutation_p(cells, fn, kind, factor, rng, n_perm):
    """Two-sided Monte-Carlo p: shuffle the labels of `factor` ('ctrl' or 'pre') inside every cell of the other factors."""
    obs = fn(cells, kind)
    groups = {}
    for (l, p, c) in cells:
        groups.setdefault((l, c) if factor == "pre" else (l, p), []).append((l, p, c))
    cnt = 0
    for _ in range(n_perm):
        v = {}
        for ks in groups.values():
            arrs = [cells[k] for k in ks]
            allv = np.concatenate(arrs)
            rng.shuffle(allv)
            i = 0
            for k, a in zip(ks, arrs):
                v[k] = allv[i:i + len(a)]
                i += len(a)
        cnt += abs(fn(v, kind)) >= abs(obs) - 1e-9
    return obs, (cnt + 1) / (n_perm + 1)


def bootstrap_ci(cells, fn, kind, rng, n_boot=5000):
    out = [fn({k: rng.choice(a, len(a), replace=True) for k, a in cells.items()}, kind) for _ in range(n_boot)]
    return np.percentile(out, [2.5, 97.5])


def holm(ps):
    order = np.argsort(ps)
    adj, run, m = np.empty(len(ps)), 0.0, len(ps)
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def planned_tests(cells, n_perm, seed=12345):
    rng = np.random.default_rng(seed)
    fam = []
    for kind, name in (("main", "memory, all 6 cells"), ("x_noise", "memory x noise (N2 minus N0)"), ("x_preview", "memory x preview (P2 minus P1)")):
        o, p = permutation_p(cells, stat_memory, kind, "ctrl", rng, n_perm)
        fam.append(("memory", name, o, bootstrap_ci(cells, stat_memory, kind, rng), p))
    for kind, name in (("main", "preview, all 6 cells"), ("x_noise", "preview x noise (N2 minus N0)")):
        o, p = permutation_p(cells, stat_preview, kind, "pre", rng, n_perm)
        fam.append(("preview", name, o, bootstrap_ci(cells, stat_preview, kind, rng), p))
    rows = []
    for f in ("memory", "preview"):
        sub = [r for r in fam if r[0] == f]
        for r, a in zip(sub, holm([r[4] for r in sub])):
            rows.append(dict(family=f, test=r[1], effect=round(r[2], 1), ci_lo=round(r[3][0], 1), ci_hi=round(r[3][1], 1), p=round(r[4], 4), p_holm=round(a, 4)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- exploratory robustness of the pooled memory effect
def memory_p(cells, rng, n_perm, pres=PR, lvls=LV):
    obs = stat_memory(cells, "main", lvls, pres)
    groups = {(l, p): (cells[(l, p, "C1")], cells[(l, p, "C2")]) for l in lvls for p in pres}
    cnt = 0
    for _ in range(n_perm):
        d = []
        for a, c in groups.values():
            allv = np.concatenate([a, c])
            rng.shuffle(allv)
            d.append(allv[len(a):].mean() - allv[:len(a)].mean())
        cnt += abs(np.mean(d)) >= abs(obs) - 1e-9
    return obs, (cnt + 1) / (n_perm + 1)


def sensitivity(main, sweep, n_perm, seed=7):
    rng = np.random.default_rng(seed)
    rows = []

    def add(name, cells, **kw):
        o, p = memory_p(cells, rng, n_perm, **kw)
        rows.append((name, round(o, 3), round(p, 4)))

    c = cells_of(seed_values(main))
    add("steps 6cm, all 6 cells", c)
    add("steps 6cm, P1 only (3 cells)", c, pres=["P1"])
    add("steps 6cm, P2 only (3 cells)", c, pres=["P2"])
    for l in LV:
        add(f"steps 6cm, level {l} (P1+P2)", c, lvls=[l])
    add("fall rate 6cm (negative = fewer falls with memory)", cells_of(seed_values(main, "fall_rate")))
    add("steps 4cm", cells_of(seed_values(main, amp=0.04)))
    add("steps 8cm", cells_of(seed_values(main, amp=0.08)))
    add("steps sinusoidal 4cm", cells_of(seed_values(main, kind="sinusoidal", amp=0.04)))
    add("steps flat", cells_of(seed_values(main, kind="flat", amp=0.0)))
    c2 = dict(c)
    x = c["N0", "P1", "C1"]
    c2["N0", "P1", "C1"] = np.array([v for v in x if v != x.min()])
    add("steps 6cm, dropping the lowest N0/P1/C1 seed", c2)
    sub = main[main.seed <= 3]
    add("steps 6cm, seeds 0-3 only (balanced)", cells_of(seed_values(sub)))
    ck = []
    for step in sorted(sweep.ckpt_steps.unique()):
        o, p = memory_p(cells_of(seed_values(sweep, ckpt=step)), rng, max(n_perm // 2, 1000))
        ck.append((int(step), round(o, 1), round(p, 4)))
    return pd.DataFrame(rows, columns=["analysis", "effect", "p"]), pd.DataFrame(ck, columns=["ckpt_steps", "effect", "p"])


# ---------------------------------------------------------------- equivalence and noise budget
def tost(a, b, margin):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = max(1 - stats.t.cdf((d + margin) / se, df), stats.t.cdf((d - margin) / se, df))
    half = stats.t.ppf(0.95, df) * se
    return d, p, (d - half, d + half)


def equivalence(main, exp):
    g = seed_values(exp[exp.grp.str.startswith("g")])
    c = cells_of(seed_values(main))
    ref = c["N1", "P2", "C2"]
    rows = []
    for tag, name in (("g8_32_gru", "window K=8 (vs K=16)"), ("g32_32_gru", "window K=32 (vs K=16)"), ("g16_16_gru", "hidden 16 (vs 32)"), ("g16_64_gru", "hidden 64 (vs 32)")):
        x = g[g.grp == tag].v.values
        for m in (50, 75):
            d, p, ci = tost(x, ref, m)
            rows.append((name, len(x), len(ref), m, round(d, 1), round(ci[0], 1), round(ci[1], 1), round(p, 3)))
    for l, name in (("N0", "memory, clean sensors, preview"), ("N1", "memory, mild imperfection, preview")):
        for m in (50, 75):
            d, p, ci = tost(c[l, "P2", "C2"], c[l, "P2", "C1"], m)
            rows.append((name, len(c[l, "P2", "C2"]), len(c[l, "P2", "C1"]), m, round(d, 1), round(ci[0], 1), round(ci[1], 1), round(p, 3)))
    return pd.DataFrame(rows, columns=["claim", "nA", "nB", "margin", "diff", "ci90_lo", "ci90_hi", "p_tost"])


def noise_budget(main):
    """Two-way (run x terrain map) variance decomposition per cell; returns the text report."""
    d = main[(main.terrain_kind == "random") & (main.amplitude == 0.06)]
    d = d[d.ckpt_steps == d.groupby("run").ckpt_steps.transform("max")]
    mse_l, sv_l = [], []
    for _, g in d.groupby(["grp", "cond"]):
        X = g.pivot_table(index="run", columns="terrain_seed", values="mean_steps").values
        n, k = X.shape
        gm, rm, tm = X.mean(), X.mean(1, keepdims=True), X.mean(0, keepdims=True)
        mse = ((X - rm - tm + gm) ** 2).sum() / ((n - 1) * (k - 1))   # run x terrain interaction + episode noise, one terrain map
        msr = k * ((rm - gm) ** 2).sum() / (n - 1)                     # between-run mean square
        mse_l.append(mse)
        sv_l.append((msr - mse) / k)                                   # training-seed variance
    mse, sv, k = float(np.mean(mse_l)), float(np.mean(sv_l)), d.terrain_seed.nunique()
    cells = cells_of(seed_values(main))
    sd = np.sqrt(np.mean([a.var(ddof=1) for a in cells.values()]))
    lines = [f"terrain maps per policy: {k}",
             f"variance of one terrain map (run x map interaction + 20 episodes): {mse:.0f} (SD {np.sqrt(mse):.0f} steps)",
             f"training-seed variance, mean over 12 cells (raw, can be negative): {sv:.0f} (SD {np.sqrt(max(sv, 0)):.0f} steps); in a few cells it is clearly positive",
             f"pooled within-cell SD of a policy's mean (observed): {sd:.1f}",
             f"share of the variance of a policy's mean that is evaluation noise at k={k}: {mse / k / (max(sv, 0) + mse / k):.0%}",
             "SD of a policy's mean with k maps (model): " + ", ".join(f"k={kk}: {np.sqrt(max(sv, 0) + mse / kk):.1f}" for kk in (k, 10, 20, 40)),
             "", "smallest detectable difference (80% power, alpha 0.05 two-sided), observed SD vs SD with 20 maps:"]
    sd20 = float(np.sqrt(max(sv, 0) + mse / 20))
    for n in (4, 8, 16, 32):
        f = (stats.t.ppf(0.975, 2 * n - 2) + stats.t.ppf(0.8, 2 * n - 2)) * np.sqrt(2 / n)
        lines.append(f"  {n:2d} seeds per group: {f * sd:5.0f} steps (observed)   {f * sd20:5.0f} steps (20 maps)")
    return "\n".join(lines)


# ---------------------------------------------------------------- key pairwise contrasts (exact permutation tests on seed means)
def exact_perm(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    x, n, obs = np.concatenate([a, b]), len(a), a.mean() - b.mean()
    cnt = tot = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        cnt += abs(x[m].mean() - x[~m].mean()) >= abs(obs) - 1e-9
        tot += 1
    return obs, cnt / tot


def key_contrasts(main, exp):
    """Pairwise contrasts of the report with exact permutation p (the training seed is the unit) and Holm within the families below."""
    c = cells_of(seed_values(main))
    ge = seed_values(exp)
    f = lambda t, k: ge[ge.grp == f"{t}_{'mlp' if k == 'C1' else 'gru'}"].v.values
    fams = []
    fams.append(("preview, 4 contrasts (C1/C2 x N1/N2)", [(f"Preview, {k}, {l} (P2-P1)", c[l, "P2", k], c[l, "P1", k]) for k in CT for l in ("N1", "N2")]))
    fams.append(("memory with preview, 3 levels", [(f"Memory with preview, {l} (C2-C1)", c[l, "P2", "C2"], c[l, "P2", "C1"]) for l in LV]))
    for k in CT:
        rng_ = [("0.2", "hz1"), ("0.4", "hz2"), ("0.6", "hz3"), ("0.8", "hz4")]
        grp = [(f"Preview range {r} m, {k} (vs none)", f(t, k), c["N1", "P1", k]) for r, t in rng_] + [(f"Preview range 1.0 m, {k} (vs none)", c["N1", "P2", k], c["N1", "P1", k])]
        fams.append((f"preview range, {k}, 5 ranges against none", grp))
    fams.append(("memory under single faults, 3 faults", [(f"Memory, {n} only (C2-C1)", f(t, "C2"), f(t, "C1")) for n, t in (("noise", "fN"), ("delay", "fD"), ("dropout", "fR"))]))
    fams.append(("loss against clean, C1, 4 conditions", [(f"C1, {n} vs clean", f(t, "C1") if t else c["N2", "P2", "C1"], c["N0", "P2", "C1"]) for n, t in (("noise only", "fN"), ("delay only", "fD"), ("dropout only", "fR"), ("all three (N2)", None))]))
    rows = []
    for fam, items in fams:
        res = [(n, a, b, *exact_perm(a, b)) for n, a, b in items]
        ph = holm(np.array([r[4] for r in res]))
        for (n, a, b, o, p), h in zip(res, ph):
            rows.append((n, f"{len(a)} vs {len(b)}", round(o, 1), round(p, 4), round(float(h), 4), fam))
    return pd.DataFrame(rows, columns=["contrast", "seeds", "effect", "p_exact", "p_holm", "family"])


def window_ablation(results):
    """Paired exact sign-flip tests of the test-time window ablation (same 8 policies, window none vs repeat / shuffle / zero)."""
    vals = {m: seed_values(load_tree(os.path.join(results, "gru_ablation", m, "stage2_eval.csv"))).set_index("run").v for m in ("none", "repeat", "shuffle", "zero")}
    rows = []
    for m in ("repeat", "shuffle", "zero"):
        dif = (vals[m] - vals["none"]).values
        obs = dif.mean()
        ps = [abs((np.array(sg) * dif).mean()) >= abs(obs) - 1e-9 for sg in itertools.product([1, -1], repeat=len(dif))]
        rows.append((m, len(dif), round(vals["none"].mean(), 1), round(vals[m].mean(), 1), round(vals[m].std(ddof=1), 1), round(obs, 1), int((dif < 0).sum()), round(float(np.mean(ps)), 4)))
    out = pd.DataFrame(rows, columns=["window", "n_policies", "mean_none", "mean_mode", "sd_mode", "change", "n_policies_worse", "p_signflip"])
    out["p_holm"] = np.round(holm(out.p_signflip.values), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--permutations", type=int, default=200000)
    a = ap.parse_args()
    out = os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    main_d = load_tree(os.path.join(a.results, "stage2_eval", "eval_noise_r", "*", "stage2_eval.csv"))
    exp_d = load_tree(os.path.join(a.results, "stage2_eval", "eval_exp", "*", "stage2_eval.csv"))
    sweep = load_tree(os.path.join(a.results, "checkpoint_sweep", "*", "stage2_eval.csv"))
    cells = cells_of(seed_values(main_d))
    print({k: len(v) for k, v in cells.items()})
    df = planned_tests(cells, a.permutations)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(out, "factorial_results.csv"), index=False)
    s1, s2 = sensitivity(main_d, sweep, max(a.permutations // 5, 1000))
    print(s1.to_string(index=False), "\n", s2.to_string(index=False))
    s1.to_csv(os.path.join(out, "sensitivity_results.csv"), index=False)
    s2.to_csv(os.path.join(out, "checkpoint_sweep_memory.csv"), index=False)
    kc = key_contrasts(main_d, exp_d)
    print(kc.to_string(index=False))
    kc.to_csv(os.path.join(out, "key_contrasts.csv"), index=False)
    wa = window_ablation(a.results)
    print(wa.to_string(index=False))
    wa.to_csv(os.path.join(out, "window_ablation_paired.csv"), index=False)
    eq = equivalence(main_d, exp_d)
    print(eq.to_string(index=False))
    eq.to_csv(os.path.join(out, "equivalence_results.csv"), index=False)
    text = noise_budget(main_d)
    print(text)
    open(os.path.join(out, "noise_budget.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
