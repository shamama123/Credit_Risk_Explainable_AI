import numpy as np
import pandas as pd

from src.calibrate import Isotonic, Platt, calibration_stats, split_newest


def test_split_newest_keeps_the_latest_rows_for_calibration():
    dates = pd.date_range("2012-01-01", periods=100, freq="D").to_numpy()[::-1]
    fit, cal = split_newest(np.arange(100), dates, share=0.1)
    assert len(cal) == 10 and len(fit) == 90
    assert dates[cal].min() > dates[fit].max()


def test_platt_and_isotonic_repair_a_shifted_pd():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.02, 0.4, 20000)
    y = rng.binomial(1, true_p)
    biased = true_p * 2
    for mapper in (Platt(), Isotonic()):
        fixed = mapper.fit(biased[:10000], y[:10000]).predict(biased[10000:])
        assert abs(fixed.mean() - y[10000:].mean()) < 0.01
        assert ((fixed > 0) & (fixed < 1)).all()


def test_calibration_stats_on_a_perfect_model():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.5, 50000)
    y = rng.binomial(1, p)
    s = calibration_stats(y, p)
    assert s["ece"] < 0.01
    assert abs(s["slope"] - 1) < 0.1 and abs(s["intercept"]) < 0.1
