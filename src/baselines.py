"""Naive baselines on the time folds: the bar every later model has to clear.

Why: a model is only worth its complexity if it beats something simple. The
constant model predicts the training default rate for everyone (no ranking at
all); the FICO-only logistic regression is what a lender could do with one
number. Training years only; 2015 stays locked (D-002).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import TRAIN_LAST_YEAR
from src.validation import metric_set, time_folds

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"


def constant_rate(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    return np.full(len(valid), train["Default"].mean())


def fico_logistic(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[["fico_n"]], train["Default"])
    return model.predict_proba(valid[["fico_n"]])[:, 1]


BASELINES = {"constant_rate": constant_rate, "fico_logistic": fico_logistic}


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    df["Default"] = df["Default"].astype(int)
    folds = time_folds(df["issue_d"])

    fold_rows, results = [], []
    for fold in folds:
        train, valid = df.iloc[fold.train], df.iloc[fold.valid]
        fold_rows.append({
            "fold": fold.name,
            "train_from": f"{train['issue_d'].min():%Y-%m}",
            "train_to": f"{train['issue_d'].max():%Y-%m}",
            "train_loans": len(train),
            "train_default_pct": round(100 * train["Default"].mean(), 2),
            "valid_loans": len(valid),
            "valid_default_pct": round(100 * valid["Default"].mean(), 2),
        })
        for name, predict in BASELINES.items():
            scores = metric_set(valid["Default"], predict(train, valid))
            results.append({"model": name, "fold": fold.name, **{k: round(v, 4) for k, v in scores.items()}})

    folds_table = pd.DataFrame(fold_rows)
    results_table = pd.DataFrame(results)
    summary = results_table.drop(columns="fold").groupby("model").agg(["mean", "std"]).round(4)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    TABLES.mkdir(parents=True, exist_ok=True)
    folds_table.to_csv(TABLES / "cv_folds.csv", index=False)
    results_table.to_csv(TABLES / "baseline_cv.csv", index=False)
    summary.to_csv(TABLES / "baseline_summary.csv")

    with pd.option_context("display.width", 160):
        print(f"Time folds (training years 2012-{TRAIN_LAST_YEAR}; 2015 locked):")
        print(folds_table.to_string(index=False))
        print("\nBaselines per fold:")
        print(results_table.to_string(index=False))
        print("\nMean and standard deviation across folds:")
        print(summary[[c for c in summary.columns if c.startswith(("gini", "pr_auc", "ks", "brier"))]].to_string())
    print("\nSaved reports/tables/cv_folds.csv, baseline_cv.csv and baseline_summary.csv")


if __name__ == "__main__":
    main()
