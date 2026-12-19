import pytest

from src.credit_risk.leakage import BANNED_ALWAYS, EXCLUDED, FEATURES, check_features

ALL_COLUMNS = {
    "id", "issue_d", "revenue", "dti_n", "loan_amnt", "fico_n", "experience_c",
    "emp_length", "purpose", "home_ownership_n", "addr_state", "zip_code",
    "Default", "title", "desc",
}


def test_every_column_has_exactly_one_role():
    assert set(FEATURES) | set(EXCLUDED) == ALL_COLUMNS
    assert not set(FEATURES) & set(EXCLUDED)


def test_approved_features_pass():
    check_features(FEATURES)


@pytest.mark.parametrize("column", sorted(set(EXCLUDED) | BANNED_ALWAYS))
def test_banned_column_is_rejected(column):
    with pytest.raises(ValueError):
        check_features(FEATURES + [column])


def test_unknown_column_is_rejected():
    with pytest.raises(ValueError):
        check_features(FEATURES + ["new_column"])
