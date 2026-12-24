import numpy as np

from src.explain import direction_check, top_adverse, tree_shap
from src.gbm import gbm_frame
from src.tune import model as xgb_model
from tests.test_gbm import applications


def fitted():
    df, y = applications(n=4000)
    X = gbm_frame(df)
    return X, xgb_model({"n_estimators": 50}, monotone=True).fit(X, y)


def test_shap_values_add_up_to_the_model_output():
    X, booster = fitted()
    shap = tree_shap(booster, X)
    margin = booster.predict(X, output_margin=True)
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=1e-4)


def test_constrained_features_push_in_the_promised_direction():
    X, booster = fitted()
    checks = direction_check(X, tree_shap(booster, X))
    assert checks.set_index("feature").loc["fico_n", "spearman"] < 0
    assert checks.set_index("feature").loc["loan_to_income", "spearman"] > 0


def test_top_adverse_picks_the_largest_upward_push():
    X, booster = fitted()
    shap = tree_shap(booster, X)
    features = list(X.columns)
    top = top_adverse(shap, features)
    row = shap.iloc[0][features]
    assert top.iloc[0] == row.idxmax()
