import numpy as np
import pandas as pd
import pytest

from src.gbm import GBM_FEATURES, gbm_frame, make_model, positive_weight


def applications(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "revenue": rng.uniform(20_000, 150_000, n),
        "dti_n": rng.uniform(0, 39, n),
        "loan_amnt": rng.uniform(1_000, 35_000, n),
        "fico_n": rng.uniform(660, 800, n),
        "emp_length": pd.Categorical(rng.choice(["NI", "5 years", "10+ years"], n)),
        "purpose": pd.Categorical(rng.choice(["credit_card", "debt_consolidation", "other"], n)),
        "home_ownership_n": pd.Categorical(rng.choice(["MORTGAGE", "OWN", "RENT"], n)),
    })
    risk = -0.02 * (df["fico_n"] - 720) + 3 * df["loan_amnt"] / df["revenue"]
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-(risk - 1.5)))).astype(int))
    return df, y


def test_frame_has_the_six_scorecard_inputs():
    df, _ = applications()
    X = gbm_frame(df)
    assert list(X.columns) == GBM_FEATURES
    assert set(X["emp_ni"].unique()) <= {0, 1}
    assert X["emp_ni"].sum() == (df["emp_length"] == "NI").sum()
    assert X["purpose"].dtype == "category"


def test_positive_weight_balances_the_classes():
    y = pd.Series([0] * 80 + [1] * 20)
    assert positive_weight(y) == pytest.approx(4.0)


@pytest.mark.parametrize("kind", ["xgboost", "lightgbm"])
def test_models_are_reproducible_probabilities(kind):
    df, y = applications()
    X = gbm_frame(df)
    p1 = make_model(kind, False, y).fit(X, y).predict_proba(X)[:, 1]
    p2 = make_model(kind, False, y).fit(X, y).predict_proba(X)[:, 1]
    assert ((p1 > 0) & (p1 < 1)).all()
    np.testing.assert_allclose(p1, p2)


@pytest.mark.parametrize("kind", ["xgboost", "lightgbm"])
def test_class_weights_raise_predicted_pd(kind):
    df, y = applications()
    X = gbm_frame(df)
    plain = make_model(kind, False, y).fit(X, y).predict_proba(X)[:, 1].mean()
    weighted = make_model(kind, True, y).fit(X, y).predict_proba(X)[:, 1].mean()
    assert weighted > plain
