import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.features import RatioFeatures, scorecard_pipeline
from src.woe import WoEBinner


def applications(n=4_000, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "revenue": rng.uniform(20_000, 150_000, n),
        "loan_amnt": rng.uniform(1_000, 35_000, n),
        "dti_n": rng.uniform(0, 40, n),
        "fico_n": rng.integers(660, 850, n).astype(float),
        "purpose": rng.choice(["a", "b"], n),
    })
    logit = -1.6 + 3 * (X["loan_amnt"] / X["revenue"] - 0.2) - 0.01 * (X["fico_n"] - 700)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


def test_ratio_values():
    X = pd.DataFrame({"revenue": [60_000.0], "loan_amnt": [12_000.0], "dti_n": [20.0]})
    out = RatioFeatures().transform(X)
    assert out["loan_to_income"].iloc[0] == pytest.approx(0.2)
    assert out["monthly_debt"].iloc[0] == pytest.approx(1_000)


def test_ratios_learn_nothing_and_leave_input_unchanged():
    X, y = applications()
    before = X.copy()
    a = RatioFeatures().fit(X.head(10)).transform(X)
    b = RatioFeatures().fit(X).transform(X)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(X, before)


def test_pipeline_fits_predicts_and_clones():
    X, y = applications()
    pipe = scorecard_pipeline(["fico_n", "loan_to_income", "purpose"])
    p = clone(pipe).fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (len(X),) and ((p > 0) & (p < 1)).all()


def test_binner_bins_only_the_requested_features():
    X, y = applications()
    binner = WoEBinner(numeric=["fico_n"], categorical=[]).fit(X, y)
    assert list(binner.tables_) == ["fico_n"]
