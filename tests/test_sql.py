import pandas as pd

from src.build_database import prepare_for_sqlite
from src.reconcile_sql_pandas import fico_band


def test_prepare_for_sqlite_types_and_target_name():
    df = pd.DataFrame({
        "issue_d": pd.to_datetime(["2014-07-01"]),
        "Default": [1],
        "purpose": pd.Categorical(["car"]),
    })
    out = prepare_for_sqlite(df)
    assert list(out.columns) == ["issue_d", "is_default", "purpose"]
    assert out["issue_d"].iloc[0] == "2014-07-01"
    assert pd.api.types.is_string_dtype(out["purpose"])
    assert "Default" in df.columns  # input unchanged


def test_fico_band_edges():
    bands = fico_band(pd.Series([662.0, 679.0, 680.0, 847.5]))
    assert bands.tolist() == ["660 to 679", "660 to 679", "680 to 699", "840 to 859"]
