"""Load the clean loan table into a SQLite database and check it against the Parquet file.

Why: SQL is the language risk and analytics teams share, and a second tool that
reproduces the same totals is a cheap correctness check (same approach as the
reconciliation in every load step).
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
DB_PATH = ROOT / "data" / "processed" / "loans.db"
TABLE = "loans"


def prepare_for_sqlite(df: pd.DataFrame) -> pd.DataFrame:
    """SQLite has no date or category type: store dates as ISO text and categories as text.

    DEFAULT is a reserved word in SQL, so the target is stored as is_default.
    """
    out = df.rename(columns={"Default": "is_default"})
    out["issue_d"] = out["issue_d"].dt.strftime("%Y-%m-%d")
    for col in out.select_dtypes("category").columns:
        out[col] = out[col].astype(str)
    return out


def write_table(df: pd.DataFrame, db_path: Path = DB_PATH, table: str = TABLE) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        df.to_sql(table, conn, if_exists="replace", index=False, chunksize=100_000)
        conn.execute(f"CREATE INDEX idx_{table}_issue ON {table}(issue_d)")
        conn.execute(f"CREATE INDEX idx_{table}_purpose ON {table}(purpose)")
        conn.execute(f"CREATE INDEX idx_{table}_state ON {table}(addr_state)")
        conn.commit()


def check(df: pd.DataFrame, db_path: Path = DB_PATH, table: str = TABLE) -> None:
    """Compare the database with the Parquet file it came from; stop if anything differs."""
    with closing(sqlite3.connect(db_path)) as conn:
        rows, defaults, amount, first, last = conn.execute(
            f"SELECT COUNT(*), SUM(is_default), SUM(loan_amnt), MIN(issue_d), MAX(issue_d) FROM {table}"
        ).fetchone()
    expected = (len(df), int(df["Default"].sum()), round(float(df["loan_amnt"].sum()), 2))
    actual = (rows, defaults, round(amount, 2))
    print(f"rows      parquet {expected[0]:>15,}   sqlite {actual[0]:>15,}")
    print(f"defaults  parquet {expected[1]:>15,}   sqlite {actual[1]:>15,}")
    print(f"amount    parquet {expected[2]:>15,.2f}   sqlite {actual[2]:>15,.2f}")
    print(f"issue dates {first} to {last}")
    if expected != actual:
        raise ValueError("SQLite table does not match the Parquet file")


def main() -> None:
    clean = pd.read_parquet(CLEAN)
    write_table(prepare_for_sqlite(clean))
    check(clean)
    print(f"database written to {DB_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
