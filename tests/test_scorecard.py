import numpy as np
import pandas as pd
import pytest

from src.scorecard import (BASE_ODDS, BASE_SCORE, PDO, fit_logistic, keep_trial, pd_from_score, points_table,
                           score_from_log_odds, total_points)
from src.woe import WoEBinner
from tests.test_woe import risky_book


def test_scaling_anchor_and_points_to_double_odds():
    assert score_from_log_odds(np.log(BASE_ODDS)) == pytest.approx(BASE_SCORE)
    assert score_from_log_odds(np.log(2 * BASE_ODDS)) == pytest.approx(BASE_SCORE + PDO)
    assert pd_from_score(BASE_SCORE) == pytest.approx(1 / (1 + BASE_ODDS))


def fitted():
    X, y = risky_book()
    binner = WoEBinner().fit(X, y)
    features = list(binner.tables_)
    model = fit_logistic(binner.transform(X)[features], y)
    return X, binner, model, features


def test_safer_woe_lowers_pd():
    _, _, model, _ = fitted()
    assert (model.coef_ < 0).all()


def test_points_add_up_to_the_model_score():
    X, binner, model, features = fitted()
    table = points_table(binner, model, features)
    log_odds_good = -model.decision_function(binner.transform(X)[features])
    exact = score_from_log_odds(log_odds_good)
    # each feature's points are rounded once, so the total is within half a point per feature
    assert np.abs(total_points(table, binner, X) - exact).max() <= 0.5 * len(features) + 1e-9


def test_keep_rule():
    ok = pd.Series([True] * 4)
    assert keep_trial(pd.Series([0.002, 0.001, -0.001, 0.003]), ok)
    assert not keep_trial(pd.Series([0.002, -0.001, -0.001, 0.003]), ok)
    assert not keep_trial(pd.Series([0.002, 0.001, 0.001, 0.003]), pd.Series([True, False, True, True]))
