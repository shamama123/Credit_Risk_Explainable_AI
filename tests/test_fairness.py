import numpy as np
import pandas as pd

from src.fairness import STATE_TO_REGION, decile_edges, group_table, psi


def test_every_state_and_dc_has_one_region():
    assert len(STATE_TO_REGION) == 51


def test_psi_is_zero_for_identical_and_large_for_shifted_data():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20000)
    edges = decile_edges(a)
    assert psi(a, a, edges) < 1e-9
    assert psi(a, a + 1.0, edges) > 0.25


def test_impact_ratio_is_relative_to_the_most_approved_group():
    groups = pd.Series(["x"] * 4 + ["y"] * 4)
    pd_values = np.array([0.05, 0.05, 0.05, 0.5, 0.05, 0.5, 0.5, 0.5])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    t = group_table(groups, pd_values, y, {"c": 0.1})
    assert t.loc["x", "approval_c"] == 0.75 and t.loc["y", "approval_c"] == 0.25
    assert t.loc["x", "impact_ratio_c"] == 1.0 and abs(t.loc["y", "impact_ratio_c"] - 1 / 3) < 1e-9
