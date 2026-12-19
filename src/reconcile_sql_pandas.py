"""Independent check: rebuild every SQL table in pandas and compare loans and defaults per group.

Why: two implementations of the same definition (SQL and pandas) that agree on every
group are strong evidence that each query was coded as intended. Both use the last
training year from src/config.py (D-002).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.build_database import CLEAN
from src.config import TRAIN_LAST_YEAR
from src.run_sql import run_query

ROOT = Path(__file__).resolve().parents[1]
INCOME_EDGES = [-np.inf, 30_000, 50_000, 75_000, 100_000, 150_000, np.inf]
INCOME_LABELS = ["1: under 30k", "2: 30k to 50k", "3: 50k to 75k",
                 "4: 75k to 100k", "5: 100k to 150k", "6: 150k and over"]


def fico_band(fico: pd.Series) -> pd.Series:
    band = ((fico - 660) // 20).astype(int)
    return (660 + 20 * band).astype(str) + " to " + (679 + 20 * band).astype(str)


def pandas_tables(train: pd.DataFrame) -> dict:
    """Group keys per query, computed in pandas the same way the SQL defines them."""
    quarter = train["issue_d"].dt.year.astype(str) + "-Q" + train["issue_d"].dt.quarter.astype(str)
    income = pd.cut(train["revenue"], INCOME_EDGES, labels=INCOME_LABELS, right=False).astype(str)
    return {
        "01_default_rate_by_vintage": ("issue_quarter", quarter),
        "02_default_rate_by_purpose": ("purpose", train["purpose"].astype(str)),
        "03_default_rate_by_state": ("addr_state", train["addr_state"].astype(str)),
        "04_default_rate_by_income_band": ("income_band", income),
        "05_default_rate_by_fico_band": ("fico_band", fico_band(train["fico_n"])),
    }


def main() -> None:
    df = pd.read_parquet(CLEAN)
    train = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR]
    print(f"Training loans {len(train):,}, defaults {int(train['Default'].sum()):,}\n")

    failures = 0
    for name, (key, groups) in pandas_tables(train).items():
        expected = train.groupby(groups.values)["Default"].agg(loans="size", defaults="sum")
        expected.index.name = key
        actual = run_query(f"sql/{name}.sql").set_index(key)[["loans", "defaults"]]
        if name.endswith("state"):
            expected = expected[expected["loans"] >= 1000]
        merged = expected.add_suffix("_pd").join(actual.add_suffix("_sql"), how="outer")
        differ = int(((merged["loans_pd"] != merged["loans_sql"])
                      | (merged["defaults_pd"] != merged["defaults_sql"])).sum())
        status = "match" if differ == 0 else f"{differ} groups differ"
        print(f"{name:34s} groups {len(merged):>3}   loans {int(actual['loans'].sum()):>9,}   {status}")
        failures += differ

    if failures:
        raise SystemExit(f"{failures} groups differ between SQL and pandas")
    print("\nAll SQL tables match pandas.")


if __name__ == "__main__":
    main()
