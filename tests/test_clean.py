import pandas as pd
import pytest

from src.credit_risk.clean import Cleaner
from src.credit_risk.leakage import FEATURES


def loans(n, **overrides):
    data = {
        "revenue": [50_000.0] * n,
        "dti_n": [20.0] * n,
        "loan_amnt": [10_000.0] * n,
        "fico_n": [700.0] * n,
        "emp_length": ["10+ years"] * n,
        "purpose": ["debt_consolidation"] * n,
        "home_ownership_n": ["RENT"] * n,
    }
    data.update(overrides)
    return pd.DataFrame(data)


@pytest.fixture
def cleaner():
    train = loans(
        6,
        revenue=[30_000.0, 40_000.0, 50_000.0, 60_000.0, 70_000.0, 9_000_000.0],
        dti_n=[0.0, 5.0, 10.0, 20.0, 30.0, 39.99],
        emp_length=["NI", "NI", "1 year", "1 year", "10+ years", "10+ years"],
        purpose=["car", "car", "other", "other", "wedding", "wedding"],
    )
    return Cleaner(min_level_count=2, revenue_quantile=0.8).fit(train)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        Cleaner().transform(loans(1))


def test_dti_clipped_to_training_range(cleaner):
    out = cleaner.transform(loans(2, dti_n=[999.0, 150.0]))
    assert out["dti_n"].tolist() == [39.99, 39.99]


def test_revenue_capped_not_dropped(cleaner):
    out = cleaner.transform(loans(2, revenue=[9_000_000.0, 45_000.0]))
    assert len(out) == 2
    assert out["revenue"].iloc[0] == cleaner.rules_["revenue_cap"]
    assert out["revenue"].iloc[1] == 45_000.0


def test_unseen_level_goes_to_fallback(cleaner):
    out = cleaner.transform(loans(1, purpose=["educational"], home_ownership_n=["OTHER"]))
    assert out["purpose"].iloc[0] == "other"
    assert out["home_ownership_n"].iloc[0] == "RENT"


def test_not_informed_kept_as_own_level(cleaner):
    out = cleaner.transform(loans(1, emp_length=["NI"]))
    assert out["emp_length"].iloc[0] == "NI"


def test_categories_identical_for_any_input(cleaner):
    a = cleaner.transform(loans(1, purpose=["car"]))
    b = cleaner.transform(loans(1, purpose=["wedding"]))
    assert list(a["purpose"].cat.categories) == list(b["purpose"].cat.categories)


def test_output_is_feature_set_and_input_unchanged(cleaner):
    raw = loans(1, dti_n=[999.0])
    out = cleaner.transform(raw)
    assert list(out.columns) == FEATURES
    assert raw["dti_n"].iloc[0] == 999.0
