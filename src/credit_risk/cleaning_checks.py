"""Evidence for the cleaning rules: odd values in each model feature.

Rules are decided on the training years only (2012-2014), so the 2015
test year plays no part in the choice. Test counts are shown only to
confirm that the same problems exist there.
"""
from pathlib import Path

import pandas as pd

from src.credit_risk.leakage import FEATURES

ROOT = Path(__file__).resolve().parents[2]
POPULATION = ROOT / "data" / "processed" / "population.parquet"
NUMERIC = ["revenue", "dti_n", "loan_amnt", "fico_n"]
QUANTILES = [0, 0.001, 0.01, 0.5, 0.99, 0.999, 1]


def rate(mask: pd.Series, target: pd.Series) -> str:
    n = int(mask.sum())
    if n == 0:
        return "0 loans"
    return f"{n:,} loans, default rate {100 * target[mask].mean():.1f}%"


def main() -> None:
    pd.set_option("display.width", 140)
    df = pd.read_parquet(POPULATION, columns=FEATURES + ["issue_d", "Default"])
    is_test = df["issue_d"].dt.year == 2015
    train, test = df[~is_test], df[is_test]
    y = train["Default"]
    print(f"Train {len(train):,} loans, default rate {100 * y.mean():.1f}%")

    print("\n1. Missing values per feature (train / test)")
    print(pd.DataFrame({"train": train[FEATURES].isna().sum(), "test": test[FEATURES].isna().sum()}))

    print("\n2. Numeric quantiles, train")
    print(train[NUMERIC].quantile(QUANTILES).round(2))

    print("\n3. Suspicious values, train (test count in brackets)")
    checks = {
        "dti_n == 999": lambda d: d["dti_n"] == 999,
        "dti_n < 0": lambda d: d["dti_n"] < 0,
        "dti_n > 100 and not 999": lambda d: (d["dti_n"] > 100) & (d["dti_n"] != 999),
        "revenue <= 0": lambda d: d["revenue"] <= 0,
        "revenue > 1,000,000": lambda d: d["revenue"] > 1_000_000,
    }
    for name, check in checks.items():
        print(f"  {name:26s} {rate(check(train), y)}  [{int(check(test).sum()):,}]")
    print(f"  {'all other loans':26s} {rate(~(train['dti_n'] == 999), y)}  (for comparison)")

    print("\n4. Categories with loan count and default rate, train")
    for col in ["emp_length", "experience_c", "home_ownership_n", "purpose"]:
        table = train.groupby(col, observed=True)["Default"].agg(loans="size", default_rate="mean")
        table["default_rate_pct"] = (100 * table.pop("default_rate")).round(1)
        table["share_pct"] = (100 * table["loans"] / len(train)).round(2)
        print(f"\n{col}\n{table.sort_values('loans', ascending=False)}")
        unseen = set(test[col].dropna().unique()) - set(train[col].dropna().unique())
        print(f"  values in test but not in train: {sorted(map(str, unseen)) or 'none'}")


if __name__ == "__main__":
    main()
