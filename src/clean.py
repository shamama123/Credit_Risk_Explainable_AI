"""Cleaning rules learned from the training years and applied to every year (D-009).

Cleaner.fit() learns the limits and the allowed category levels from
training loans only; Cleaner.transform() applies them to any data, so the
2015 test year never influences a rule.
"""
import json
from pathlib import Path

import pandas as pd

from src.leakage import FEATURES, check_features

ROOT = Path(__file__).resolve().parents[1]
POPULATION = ROOT / "data" / "processed" / "population.parquet"
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
RULES = ROOT / "reports" / "tables" / "cleaning_rules.json"
TEST_YEAR = 2015
# Carried through unchanged: keys, target, and geography for fairness checks only (D-008).
KEEP = ["id", "issue_d", "Default", "addr_state", "zip_code"]

# Where a rare or unseen level goes, per categorical feature.
FALLBACK = {"purpose": "other", "home_ownership_n": "RENT", "emp_length": "NI"}


class Cleaner:
    def __init__(self, min_level_count: int = 1000, revenue_quantile: float = 0.999):
        self.min_level_count = min_level_count
        self.revenue_quantile = revenue_quantile
        self.rules_: dict | None = None

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        levels = {}
        for col, fallback in FALLBACK.items():
            counts = train[col].astype("string").value_counts()
            keep = set(counts[counts >= self.min_level_count].index) | {fallback}
            levels[col] = sorted(keep)
        self.rules_ = {
            "dti_n": [float(train["dti_n"].min()), float(train["dti_n"].max())],
            "revenue_cap": float(train["revenue"].quantile(self.revenue_quantile)),
            "levels": levels,
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.rules_ is None:
            raise RuntimeError("Call fit() on training data before transform()")
        out = df[FEATURES].copy()
        low, high = self.rules_["dti_n"]
        out["dti_n"] = out["dti_n"].clip(low, high)
        out["revenue"] = out["revenue"].clip(upper=self.rules_["revenue_cap"])
        for col, fallback in FALLBACK.items():
            allowed = self.rules_["levels"][col]
            values = out[col].astype("string")
            values = values.where(values.isin(allowed), fallback)
            out[col] = pd.Categorical(values, categories=allowed)
        check_features(out.columns)
        return out


def changed(before: pd.Series, after: pd.Series) -> int:
    """Count values a rule changed; missing on both sides counts as unchanged."""
    same = before.eq(after) | (before.isna() & after.isna())
    return int((~same).sum())


def changes(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Count the loans each rule changed."""
    counts = {
        "dti_n clipped": changed(raw["dti_n"], clean["dti_n"]),
        "revenue capped": changed(raw["revenue"], clean["revenue"]),
    }
    for col in FALLBACK:
        counts[f"{col} remapped"] = changed(raw[col].astype("string"), clean[col].astype("string"))
    return counts


def main() -> None:
    df = pd.read_parquet(POPULATION)
    is_test = df["issue_d"].dt.year == TEST_YEAR
    cleaner = Cleaner().fit(df[~is_test])

    clean = pd.concat([df[KEEP], cleaner.transform(df)], axis=1)
    if len(clean) != len(df) or clean["Default"].sum() != df["Default"].sum():
        raise ValueError("Cleaning changed the number of loans or defaults")

    report = pd.DataFrame({
        "train": changes(df[~is_test], clean[~is_test]),
        "test": changes(df[is_test], clean[is_test]),
    })
    print(f"Rules learned on {int((~is_test).sum()):,} training loans:")
    print(json.dumps(cleaner.rules_, indent=2))
    print("\nLoans changed by each rule:")
    print(report)
    print(f"\nRows {len(clean):,}, defaults {int(clean['Default'].sum()):,} (unchanged)")

    RULES.parent.mkdir(parents=True, exist_ok=True)
    RULES.write_text(json.dumps(cleaner.rules_, indent=2) + "\n")
    clean.to_parquet(CLEAN, index=False)
    print(f"Wrote {CLEAN.relative_to(ROOT)} and {RULES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
