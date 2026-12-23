"""Ratio features built from one application's own values (D-014).

Why: loan size matters relative to income, not on its own (Day 9 and Day 10).
These ratios learn nothing from data, so they cannot leak between periods. In
their own module so that the scorecard and the feature experiments can both
use them without importing each other.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RATIOS = ["loan_to_income", "monthly_debt"]


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Adds ratios built from one application's own values; nothing is learned in fit()."""

    def fit(self, X: pd.DataFrame, y=None) -> "RatioFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        income = X["revenue"].clip(lower=1)
        X["loan_to_income"] = X["loan_amnt"] / income
        X["monthly_debt"] = X["dti_n"] / 100 * income / 12
        return X
