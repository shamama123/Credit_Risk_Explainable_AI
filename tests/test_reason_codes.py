import pandas as pd

from src.gbm import GBM_FEATURES
from src.reason_codes import CODES, TEXTS, example_applicant, format_value, reason_summary, reasons


def test_every_feature_has_a_code_and_two_texts():
    assert set(CODES) == set(GBM_FEATURES) == set(TEXTS)
    assert all(len(pair) == 2 and all(pair) for pair in TEXTS.values())


def test_only_upward_pushes_become_reasons_largest_first_at_most_four():
    contribs = pd.Series({"fico_n": 0.30, "dti_n": -0.20, "loan_to_income": 0.50, "purpose": 0.05,
                          "home_ownership_n": 0.01, "emp_ni": 0.10})
    out = reasons(contribs, example_applicant().iloc[0], max_reasons=4, min_push=0.02)
    assert [r["feature"] for r in out] == ["loan_to_income", "fico_n", "emp_ni", "purpose"]


def test_no_reason_when_nothing_raises_the_pd():
    contribs = pd.Series({f: -0.1 for f in GBM_FEATURES})
    assert reasons(contribs, example_applicant().iloc[0]) == []


def test_values_are_formatted_per_language():
    assert format_value("loan_to_income", 0.42, 0) == "42%"
    assert format_value("loan_to_income", 0.42, 1) == "42 %"
    assert format_value("purpose", "debt_consolidation", 1) == "Umschuldung"
    assert format_value("purpose", "unknown_level", 0) == "unknown level"


def test_vectorised_summary_matches_the_per_applicant_rule():
    contribs = pd.DataFrame([{"fico_n": 0.30, "dti_n": -0.20, "loan_to_income": 0.50, "purpose": 0.05,
                              "home_ownership_n": 0.03, "emp_ni": 0.10},
                             {f: -0.1 for f in GBM_FEATURES}])
    counts, first, given = reason_summary(contribs)
    assert list(counts) == [4, 0]
    assert list(first) == ["loan_to_income", "none"]
    assert not given.loc[0, "home_ownership_n"] and given.loc[0, "purpose"]
