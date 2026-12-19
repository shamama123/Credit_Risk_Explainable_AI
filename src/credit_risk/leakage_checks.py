"""Evidence for the leakage audit on the 2012-2015 population.

Read-only checks on the free-text and geography columns: whether their
availability changes over time, and how strongly they separate defaults.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POPULATION = ROOT / "data" / "processed" / "population.parquet"

pd.set_option("display.width", 160)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    df = pd.read_parquet(POPULATION)
    year = df["issue_d"].dt.year

    section("Free text: share of loans with desc / title filled, by issue year")
    filled = pd.DataFrame({
        "loans": df.groupby(year).size(),
        "desc_filled_pct": (100 * df["desc"].notna().groupby(year).mean()).round(1),
        "title_filled_pct": (100 * df["title"].notna().groupby(year).mean()).round(1),
    })
    print(filled.to_string())

    section("Default rate with and without desc, by issue year")
    has_desc = df["desc"].notna().map({True: "desc_filled", False: "desc_empty"})
    by_desc = (100 * df.groupby([year, has_desc])["Default"].mean()).round(1).unstack()
    print(by_desc.to_string())

    section("Title vs purpose: distinct titles and the most common ones")
    print(f"distinct titles: {df['title'].nunique():,}")
    print(df["title"].str.lower().value_counts().head(10).to_string())

    section("Geography: how much default rates vary by area")
    for col, min_loans in (("addr_state", 1000), ("zip_code", 500)):
        rates = df.groupby(col, observed=True)["Default"].agg(["size", "mean"])
        big = rates[rates["size"] >= min_loans]
        print(f"{col}: {rates.shape[0]} values; among {big.shape[0]} with at least {min_loans:,} loans, "
              f"default rate ranges {100 * big['mean'].min():.1f}% to {100 * big['mean'].max():.1f}%")
        small = (rates["size"] < 100).sum()
        print(f"  values with fewer than 100 loans: {small}")


if __name__ == "__main__":
    main()
