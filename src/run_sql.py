"""Run a .sql file against the project database and print the result.

Why: every query goes through one runner, so shared settings reach all of them
the same way. The last training year (D-002) is passed as the named parameter
:train_last_year, so SQL files never contain the year themselves and the 2015
test year stays out of exploratory analysis.
"""
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.build_database import DB_PATH
from src.config import TRAIN_LAST_YEAR


def run_query(sql_path: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    sql = Path(sql_path).read_text()
    params = {"train_last_year": str(TRAIN_LAST_YEAR)}
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m src.run_sql sql/<file>.sql")
    result = run_query(sys.argv[1])
    with pd.option_context("display.max_rows", 200, "display.width", 200, "display.max_columns", None):
        print(result.to_string(index=False))
    print(f"\n{len(result)} rows")


if __name__ == "__main__":
    main()
