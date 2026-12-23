"""Logistic scorecard on WoE features, scaled to points and scored on the time folds (D-011, D-012).

Why: the scorecard is the bank-standard model and the benchmark every later
model has to beat. A logistic regression on WoE values turns each bin into a
fixed number of points, so a score can be explained line by line. The three
weak features are tested one at a time against the core features, and only kept
if they help out of time (D-012). Training years only; 2015 stays locked.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import TRAIN_LAST_YEAR
from src.leakage import FEATURES
from src.ratios import RatioFeatures
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set, time_folds
from src.woe import NUMERIC, WoEBinner

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
# Loan size enters relative to income, which replaces both loan amount and income (D-014).
CORE = ["fico_n", "dti_n", "loan_to_income"]
TRIAL = ["purpose", "home_ownership_n", "emp_length"]
# Scaling: 600 points means odds of 50 goods to 1 bad; every 20 points doubles the odds.
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
FACTOR = PDO / np.log(2)
UNSEEN = "unseen or missing"  # scored as average risk (WoE 0)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def fit_logistic(woe: pd.DataFrame, y: pd.Series) -> LogisticRegression:
    """Unpenalised: WoE values already share one scale, and the points must follow the data."""
    return LogisticRegression(alpha=0.0, max_iter=1000).fit(woe, y)


def score_from_log_odds(log_odds_good):
    return OFFSET + FACTOR * np.asarray(log_odds_good)


def pd_from_score(score):
    return 1 / (1 + np.exp((np.asarray(score) - OFFSET) / FACTOR))


def scorecard_binner() -> WoEBinner:
    return WoEBinner(numeric=NUMERIC + ["loan_to_income"])


def cross_validate(df: pd.DataFrame, y: pd.Series, feature_sets: dict) -> pd.DataFrame:
    """Bins and model refitted inside every fold, scored on the fold's next half-year."""
    rows = []
    X = RatioFeatures().transform(df[FEATURES])
    for fold in time_folds(df["issue_d"]):
        binner = scorecard_binner().fit(X.loc[fold.train], y[fold.train])
        woe_train = binner.transform(X.loc[fold.train])
        woe_valid = binner.transform(X.loc[fold.valid])
        for name, features in feature_sets.items():
            model = fit_logistic(woe_train[features], y[fold.train])
            scores = metric_set(y[fold.valid], model.predict_proba(woe_valid[features])[:, 1])
            # higher WoE means safer, so every coefficient on PD should be negative
            rows.append({"features": name, "fold": fold.name, **scores,
                         "signs_ok": bool((model.coef_ < 0).all())})
    return pd.DataFrame(rows)


def keep_trial(gains: pd.Series, signs_ok: pd.Series) -> bool:
    """D-012: keep a weak feature only if it raises Gini on average and in 3 of 4 folds, with the right sign."""
    return gains.mean() > 0 and (gains > 0).sum() >= 3 and signs_ok.all()


def points_table(binner: WoEBinner, model: LogisticRegression, features: list) -> pd.DataFrame:
    """Points per bin: the scaled score split so that a loan's points add up to its total score."""
    rows = []
    intercept_share = (OFFSET - FACTOR * model.intercept_[0]) / len(features)
    for feature, coef in zip(features, model.coef_[0]):
        table = binner.tables_[feature]
        for bin_label, row in table.iterrows():
            rows.append({"feature": feature, "bin": str(bin_label), "loans": int(row["loans"]),
                         "default_rate_pct": round(row["default_rate_pct"], 2), "woe": round(row["woe"], 3),
                         "points": int(round(-FACTOR * coef * row["woe"] + intercept_share))})
        rows.append({"feature": feature, "bin": UNSEEN, "loans": 0, "default_rate_pct": np.nan, "woe": 0.0,
                     "points": int(round(intercept_share))})
    return pd.DataFrame(rows)


def total_points(table: pd.DataFrame, binner: WoEBinner, X: pd.DataFrame) -> pd.Series:
    total = pd.Series(0, index=X.index)
    for feature, part in table.groupby("feature", sort=False):
        lookup = dict(zip(part["bin"], part["points"]))
        bins = binner.assign(feature, X[feature]).astype(object)
        total += bins.map(lookup).fillna(lookup[UNSEEN]).astype(int)
    return total


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    # 1. Trial: each weak feature added to the core features on its own.
    sets = {"core": CORE, **{f"core+{t}": CORE + [t] for t in TRIAL}}
    cv = cross_validate(df, y, sets)
    core = cv[cv["features"] == "core"].set_index("fold")
    trial_rows, kept = [], []
    for t in TRIAL:
        run = cv[cv["features"] == f"core+{t}"].set_index("fold")
        gains = run["gini"] - core["gini"]
        keep = keep_trial(gains, run["signs_ok"])
        kept += [t] if keep else []
        trial_rows.append({"feature": t, "gini_gain_mean": round(gains.mean(), 4),
                           "folds_improved": int((gains > 0).sum()), "signs_ok": bool(run["signs_ok"].all()),
                           "kept": keep})
    trial = pd.DataFrame(trial_rows)

    # 2. Final feature set on the folds, then fitted on all training years.
    final_features = CORE + kept
    final_cv = cross_validate(df, y, {"final": final_features})
    X = RatioFeatures().transform(df[FEATURES])
    binner = scorecard_binner().fit(X, y)
    woe = binner.transform(X)
    model = fit_logistic(woe[final_features], y)
    table = points_table(binner, model, final_features)

    TABLES.mkdir(parents=True, exist_ok=True)
    cv_all = pd.concat([cv, final_cv], ignore_index=True)
    cv_all.round(4).to_csv(TABLES / "scorecard_cv.csv", index=False)
    trial.to_csv(TABLES / "scorecard_trial.csv", index=False)
    table.to_csv(TABLES / "scorecard_points.csv", index=False)

    start_experiment()
    for name, features in {**sets, "final": final_features}.items():
        log_cv_run(f"scorecard_{name}",
                   {"model": "woe_logistic", "features": ",".join(features), "folds": "D-011", "binning": "D-012"},
                   cv_all[cv_all["features"] == name],
                   [TABLES / "scorecard_points.csv"] if name == "final" else [])

    summary = cv_all.groupby("features", sort=False)[["gini", "ks", "pr_auc", "brier"]].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(f"WoE logistic scorecard, training loans 2012-{TRAIN_LAST_YEAR}; 2015 locked.\n")
        print("Cross-validated on the 4 time folds (FICO-only baseline: Gini 0.162, KS 0.122, Brier 0.1394):")
        print(summary.to_string())
        print("\nTrial of the weak features against the core features (D-012):")
        print(trial.to_string(index=False))
        print(f"\nFinal features: {', '.join(final_features)}")
        print("\nScorecard points (600 = odds 50:1, +20 points doubles the odds):")
        print(table.to_string(index=False))
        scores = total_points(table, binner, X)
        print(f"\nScore range in training: {scores.min()} to {scores.max()}, median {int(scores.median())}")
        print(f"Break-even PD of 9% (problem statement) is a score of about "
              f"{score_from_log_odds(np.log(0.91 / 0.09)):.0f}")
    print("\nSaved reports/tables/scorecard_cv.csv, scorecard_trial.csv and scorecard_points.csv; runs logged in MLflow")


if __name__ == "__main__":
    main()
