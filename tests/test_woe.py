import numpy as np
import pandas as pd
import pytest

from src.woe import WoEBinner, categorical_groups, flag_groups, iv_strength, summarise


def risky_book(n=20_000, seed=0):
    """Default risk falls with fico_n and rises with dti_n; purpose 'b' is riskier."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "fico_n": rng.integers(660, 850, n).astype(float),
        "dti_n": rng.uniform(0, 40, n),
        "purpose": rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1]),
    })
    logit = -1.5 - 0.02 * (X["fico_n"] - 700) + 0.03 * (X["dti_n"] - 18) + 0.5 * (X["purpose"] == "b")
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


def test_numeric_bins_are_monotonic_and_large_enough():
    X, y = risky_book()
    binner = WoEBinner().fit(X, y)
    for feature, increasing in [("fico_n", False), ("dti_n", True)]:
        table = binner.tables_[feature]
        steps = np.diff(table["default_rate_pct"].to_numpy())
        assert (steps >= 0).all() if increasing else (steps <= 0).all()
        assert (table["share_pct"] >= 5 - 1e-9).all()


def test_safer_bins_have_positive_woe():
    X, y = risky_book()
    table = WoEBinner().fit(X, y).tables_["fico_n"]
    average = 100 * y.mean()
    assert (table.loc[table["default_rate_pct"] < average, "woe"] > 0).all()
    assert (table.loc[table["default_rate_pct"] > average, "woe"] < 0).all()


def test_iv_known_value():
    # bin A: 80 goods, 20 bads; bin B: 20 goods, 80 bads
    bins = pd.Series(["A"] * 100 + ["B"] * 100)
    y = pd.Series([0] * 80 + [1] * 20 + [0] * 20 + [1] * 80)
    expected = 2 * (0.8 - 0.2) * np.log(0.8 / 0.2)
    assert summarise(bins, y, smoothing=0)["iv_part"].sum() == pytest.approx(expected)


def test_unseen_category_gets_neutral_woe():
    X, y = risky_book()
    binner = WoEBinner().fit(X, y)
    new = X.head(3).assign(purpose=["a", "never_seen", "c"])
    assert binner.transform(new)["purpose"].iloc[1] == 0.0


def test_small_levels_are_pooled():
    x = pd.Series(["big"] * 90 + ["tiny1"] * 4 + ["tiny2"] * 6)
    y = pd.Series([0] * 80 + [1] * 10 + [1] * 4 + [1] * 3 + [0] * 3)
    groups = categorical_groups(x, y, min_share=0.2)
    assert groups["tiny1"] == groups["tiny2"]


def test_transform_needs_fit_and_keeps_rows():
    X, y = risky_book(n=2_000)
    with pytest.raises(RuntimeError):
        WoEBinner().transform(X)
    assert WoEBinner().fit(X, y).transform(X).shape == (len(X), 3)


def test_iv_strength_labels():
    assert iv_strength(0.01) == "not useful" and iv_strength(0.15) == "medium" and iv_strength(0.6) == "suspicious"


def test_flagged_feature_has_two_bins():
    x = pd.Series(["1 year", "NI", "10+ years", "NI", "3 years"])
    groups = flag_groups(x, "NI")
    assert set(groups.values()) == {"NI", "not NI"} and groups["NI"] == "NI"


def test_small_scale_bins_get_distinct_labels():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"fico_n": rng.uniform(0.0, 0.6, 20_000)})
    y = pd.Series((rng.random(20_000) < 0.1 + 0.3 * X["fico_n"]).astype(int))
    table = WoEBinner(numeric=["fico_n"], categorical=[]).fit(X, y).tables_["fico_n"]
    assert table.index.is_unique and len(table) > 2
