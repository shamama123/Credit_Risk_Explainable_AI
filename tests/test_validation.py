import numpy as np
import pandas as pd
import pytest

from src.validation import ks_statistic, metric_set, time_folds


def issue_dates():
    return pd.Series(pd.date_range("2012-01-01", "2014-12-01", freq="MS").repeat(10))


def test_every_fold_trains_on_the_past_only():
    dates = issue_dates()
    for fold in time_folds(dates):
        assert dates.iloc[fold.train].max() < dates.iloc[fold.valid].min()


def test_validation_windows_cover_2013_to_2014_once():
    dates = issue_dates()
    folds = time_folds(dates)
    valid = np.concatenate([f.valid for f in folds])
    assert len(folds) == 4
    assert len(valid) == len(set(valid)) == (dates >= "2013-01-01").sum()


def test_test_year_cannot_enter_the_folds():
    dates = pd.concat([issue_dates(), pd.Series(pd.to_datetime(["2015-01-01"]))], ignore_index=True)
    with pytest.raises(ValueError):
        time_folds(dates)


def test_constant_prediction_has_no_ranking_power():
    y = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 1])
    m = metric_set(y, np.full(len(y), 0.3))
    assert m["gini"] == pytest.approx(0) and m["ks"] == pytest.approx(0)
    assert m["pr_auc"] == pytest.approx(y.mean())
    assert m["brier"] == pytest.approx(np.mean((0.3 - y) ** 2))


def test_perfect_ranking_scores_one():
    y = np.array([0, 0, 1, 1])
    m = metric_set(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["gini"] == pytest.approx(1) and m["ks"] == pytest.approx(1)


def test_ks_known_value():
    # bads at 0.4, 0.9; goods at 0.1, 0.5: best cut separates half of each -> KS 0.5
    assert ks_statistic([0, 1, 0, 1], [0.1, 0.4, 0.5, 0.9]) == pytest.approx(0.5)
