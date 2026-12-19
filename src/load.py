"""Load the raw Lending Club CSV with explicit types and save it as Parquet.

Only types change here, never values: cleaning rules come later in clean.py.
A reconciliation check compares the CSV and the saved Parquet file.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "LC_loans_granting_model_dataset.csv"
OUT = ROOT / "data" / "processed" / "loans_typed.parquet"

DTYPES = {
    "id": "int64",
    "issue_d": "string",
    "revenue": "float64",
    "dti_n": "float64",
    "loan_amnt": "float64",
    "fico_n": "float64",
    "experience_c": "int8",
    "emp_length": "category",
    "purpose": "category",
    "home_ownership_n": "category",
    "addr_state": "category",
    "zip_code": "category",
    "Default": "int8",
    "title": "string",
    "desc": "string",
}


def totals(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "defaults": int(df["Default"].sum()),
        "loan_amnt_sum": round(float(df["loan_amnt"].sum()), 2),
    }


def main() -> None:
    df = pd.read_csv(RAW, dtype=DTYPES)
    unexpected = set(df.columns) - set(DTYPES)
    if unexpected:
        raise ValueError(f"Columns without an explicit type: {sorted(unexpected)}")

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    if df["issue_d"].isna().any():
        raise ValueError(f"{df['issue_d'].isna().sum()} issue dates could not be parsed")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    back = pd.read_parquet(OUT)
    before, after = totals(df), totals(back)
    print("check                       csv             parquet")
    for key in before:
        print(f"{key:<15}{before[key]:>20,}{after[key]:>20,}")
    assert before == after, "Reconciliation failed: CSV and Parquet differ"
    print(f"\nSaved {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:,.0f} MB)")
    print(back.dtypes.to_string())


if __name__ == "__main__":
    main()
