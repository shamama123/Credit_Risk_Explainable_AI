import numpy as np

from src.oot import gini_gain_interval


def test_gini_gain_interval_detects_a_better_model():
    rng = np.random.default_rng(0)
    risk = rng.normal(size=20000)
    y = rng.binomial(1, 1 / (1 + np.exp(-(risk - 1.5))))
    good = risk + rng.normal(scale=0.5, size=risk.size)
    weak = risk + rng.normal(scale=2.0, size=risk.size)
    out = gini_gain_interval(y, good, weak, n_boot=50)
    assert out["gini_gain"] > 0 and out["ci_low"] > 0 and out["share_positive"] == 1.0


def test_gini_gain_interval_is_zero_for_the_same_model():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=5000)
    y = rng.binomial(1, p)
    out = gini_gain_interval(y, p, p, n_boot=20)
    assert out["gini_gain"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0
