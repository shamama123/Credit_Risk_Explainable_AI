"""Out-of-time test: the 2015 loans, opened once.

Why: every choice so far (features, models, constraints, calibration) was made on
2012-2014 only (D-002, D-011). This script is the single place that reads the 2015
loans. Final models are fitted as fixed in D-018: each model on the older 90% of
the 2012-2014 loans, Platt scaling on the newest 10%. Results are reported for the
whole year and per half-year, with a paired bootstrap interval for the Gini gain
of XGBoost over the scorecard. Nothing is refitted or tuned after this run.
A second run only reproduces the saved result and needs --rerun.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.baselines import fico_logistic
from src.calibrate import Platt, calibration_stats, fitted_models, split_newest
from src.config import TRAIN_LAST_YEAR
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
RESULTS = TABLES / "oot_results.csv"

TEST_YEAR = TRAIN_LAST_YEAR + 1
N_BOOT = 200
SEED = 42


def gini_gain_interval(y, p_challenger, p_benchmark, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap over loans: the same resample scores both models."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        gains.append(2 * roc_auc_score(y[idx], p_challenger[idx]) - 2 * roc_auc_score(y[idx], p_benchmark[idx]))
    point = 2 * roc_auc_score(y, p_challenger) - 2 * roc_auc_score(y, p_benchmark)
    low, high = np.percentile(gains, [2.5, 97.5])
    return {"gini_gain": float(point), "ci_low": float(low), "ci_high": float(high),
            "share_positive": float(np.mean(np.array(gains) > 0))}


def score_rows(name: str, y, p, period: str) -> dict:
    return {"model": name, "period": period, "loans": len(y), **metric_set(y, p), **calibration_stats(y, p)}


def main() -> None:
    if RESULTS.exists() and "--rerun" not in sys.argv:
        print(f"{RESULTS.name} exists: the test year has been opened. Saved result:\n")
        print(pd.read_csv(RESULTS).to_string(index=False))
        print("\nRun with --rerun only to reproduce it; nothing may be changed in response.")
        return

    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TEST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)
    years = df["issue_d"].dt.year.to_numpy()
    train_idx, test_idx = np.flatnonzero(years <= TRAIN_LAST_YEAR), np.flatnonzero(years == TEST_YEAR)

    fit_idx, cal_idx = split_newest(train_idx, df["issue_d"].to_numpy())
    preds = {}
    for name, predict in fitted_models(df, y, fit_idx).items():
        platt = Platt().fit(predict(cal_idx), y.iloc[cal_idx])
        raw = predict(test_idx)
        preds[f"{name}_raw"] = raw
        preds[f"{name}_platt"] = platt.predict(raw)
    preds["fico_only"] = fico_logistic(df.iloc[train_idx], df.iloc[test_idx])

    y_test = y.iloc[test_idx].to_numpy()
    half = np.where(df["issue_d"].iloc[test_idx].dt.month <= 6, f"{TEST_YEAR} H1", f"{TEST_YEAR} H2")
    rows = []
    for name, p in preds.items():
        rows.append(score_rows(name, y_test, p, str(TEST_YEAR)))
        for h in sorted(set(half)):
            mask = half == h
            rows.append(score_rows(name, y_test[mask], p[mask], h))
    results = pd.DataFrame(rows)
    gain = gini_gain_interval(y_test, preds["xgboost_monotone_platt"], preds["scorecard_platt"])

    cv = pd.read_csv(TABLES / "calibration_summary.csv")
    cv = cv[cv["method"] == "platt"].set_index("model")["gini"]
    year = results[results["period"] == str(TEST_YEAR)].set_index("model")
    year["cv_gini"] = [cv.get(m.replace("_platt", "").replace("_raw", ""), np.nan) for m in year.index]
    year["gini_change_vs_cv"] = year["gini"] - year["cv_gini"]

    TABLES.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(RESULTS, index=False)
    pd.DataFrame([gain]).round(4).to_csv(TABLES / "oot_gini_gain.csv", index=False)
    start_experiment()
    for name in preds:
        part = results[(results["model"] == name) & (results["period"] == str(TEST_YEAR))]
        log_cv_run(f"oot_{TEST_YEAR}_{name}", {"test_year": TEST_YEAR, "train_years": f"2012-{TRAIN_LAST_YEAR}"},
                   part, [RESULTS])

    pd.set_option("display.width", 200)
    print(f"Out-of-time test on {TEST_YEAR}: {len(test_idx):,} loans, default rate {y_test.mean():.4f}. "
          f"Models fitted on 2012-{TRAIN_LAST_YEAR} only.\n")
    print(year[["gini", "cv_gini", "gini_change_vs_cv", "ks", "pr_auc", "brier", "ece", "mean_pd",
                "default_rate", "slope", "intercept"]].round(4).to_string())
    print("\nBy half-year:")
    halves = results[results["period"] != str(TEST_YEAR)]
    print(halves[["model", "period", "loans", "gini", "ece", "mean_pd", "default_rate"]].round(4).to_string(index=False))
    print(f"\nGini gain of XGBoost over the scorecard (both Platt), {N_BOOT} paired bootstrap resamples:")
    print(pd.DataFrame([gain]).round(4).to_string(index=False))
    print(f"\nSaved reports/tables/{RESULTS.name} and oot_gini_gain.csv; runs logged in MLflow")


if __name__ == "__main__":
    main()
