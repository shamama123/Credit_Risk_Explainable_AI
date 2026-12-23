import numpy as np

from src.gbm import GBM_FEATURES, gbm_frame
from src.tune import MONOTONE, constraints, model
from tests.test_gbm import applications


def test_every_feature_has_a_direction():
    assert set(MONOTONE) == set(GBM_FEATURES)
    assert constraints().count(",") == len(GBM_FEATURES) - 1


def test_constrained_model_never_raises_pd_with_higher_fico():
    df, y = applications(n=3000)
    X = gbm_frame(df)
    m = model({"n_estimators": 100}, monotone=True).fit(X, y)
    row = X.iloc[[0] * 50].copy()
    row["fico_n"] = np.linspace(660, 820, 50)
    p = m.predict_proba(row)[:, 1]
    assert (np.diff(p) <= 1e-9).all()


def test_constrained_model_never_lowers_pd_with_higher_loan_to_income():
    df, y = applications(n=3000)
    X = gbm_frame(df)
    m = model({"n_estimators": 100}, monotone=True).fit(X, y)
    row = X.iloc[[1] * 50].copy()
    row["loan_to_income"] = np.linspace(0.01, 0.6, 50)
    p = m.predict_proba(row)[:, 1]
    assert (np.diff(p) >= -1e-9).all()
