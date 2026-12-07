"""Unit tests of the pure statistics helpers in scripts/pooled_analysis.py (no simulation, no results/ folder needed)."""
import importlib.util
import os

import numpy as np

_spec = importlib.util.spec_from_file_location("pooled_analysis", os.path.join(os.path.dirname(__file__), "..", "scripts", "pooled_analysis.py"))
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)


def test_holm_matches_hand_calculation():
    adj = pa.holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_tost_declares_equivalence_only_inside_margin():
    rng = np.random.default_rng(0)
    a, b = rng.normal(500, 20, 12), rng.normal(502, 20, 12)
    assert pa.tost(a, b, 60)[1] < 0.05      # tiny difference, wide margin -> equivalent
    assert pa.tost(a, b, 2)[1] > 0.05       # margin smaller than the noise -> not shown


def test_permutation_p_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(1)

    def cells(shift):
        return {(l, p, c): rng.normal(500 + (shift if c == "C2" else 0), 15, 6) for l in pa.LV for p in pa.PR for c in pa.CT}

    _, p_shift = pa.permutation_p(cells(60), pa.stat_memory, "main", "ctrl", np.random.default_rng(2), 2000)
    _, p_null = pa.permutation_p(cells(0), pa.stat_memory, "main", "ctrl", np.random.default_rng(2), 2000)
    assert p_shift < 0.01 and p_null > 0.05


def test_stat_memory_is_mean_of_cell_differences():
    v = {(l, p, c): np.array([100.0 if c == "C1" else 130.0] * 3) for l in pa.LV for p in pa.PR for c in pa.CT}
    assert pa.stat_memory(v, "main") == 30.0 and pa.stat_memory(v, "x_noise") == 0.0
