"""Profile the raw Lending Club CSV before any cleaning.

Prints shape, column types, missing values, duplicates, number summaries,
category counts, the issue-date range and the default rate. Read-only:
the raw file is never changed.
"""
from pathlib import Path

import pandas as pd

RAW = (Path(__file__).resolve().parents[1]
       / "data" / "raw" / "LC_loans_granting_model_dataset.csv")

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    df = pd.read_csv(RAW, low_memory=False)

    section("Size")
    print(f"rows: {len(df):,}   columns: {df.shape[1]}   "
          f"memory: {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB")

    section("Columns: type, missing share, distinct values")
    overview = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    print(overview.to_string())

    section("Duplicates")
    print(f"exact duplicate rows: {df.duplicated().sum():,}")
    for col in ("id", "member_id"):
        if col in df.columns:
            print(f"duplicate {col}: {df[col].duplicated().sum():,}")

    section("Numeric summaries")
    num = df.select_dtypes("number")
    print(num.describe(percentiles=[0.01, 0.5, 0.99]).T.round(2).to_string())

    section("Text columns with up to 20 values")
    for col in df.select_dtypes(exclude="number").columns:
        if df[col].nunique() <= 20:
            counts = df[col].value_counts(dropna=False)
            print(f"\n{col}:")
            print(counts.to_string())

    date_cols = [c for c in df.columns if "date" in c.lower() or c.lower().startswith("issue")]
    section(f"Date columns {date_cols}")
    year = None
    for col in date_cols:
        parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
        print(f"{col}: {parsed.min()} to {parsed.max()}, unparsed {parsed.isna().sum():,}")
        if year is None and parsed.notna().any():
            year = parsed.dt.year

    target = next((c for c in df.columns if c.lower() == "default"), None)
    section(f"Target column: {target}")
    if target:
        print(df[target].value_counts(dropna=False).to_string())
        print(f"default rate: {df[target].mean():.2%}")
        if year is not None:
            by_year = df.groupby(year)[target].agg(["size", "mean"])
            by_year.columns = ["loans", "default_rate"]
            by_year["default_rate"] = (by_year["default_rate"] * 100).round(2)
            print("\nby issue year:")
            print(by_year.to_string())


if __name__ == "__main__":
    main()
