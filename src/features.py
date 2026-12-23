"""Ratio features and the full scorecard pipeline: ratios, then WoE bins, then logistic regression.

Why: The D-013 scorecard showed loan amount earns almost as many points as FICO once income
is in the model, which suggests that the loan relative to income is the risk.
The dataset has no instalment, term, credit history or revolving balance
columns, so the plan's other ratios cannot be built here. Two can: loan to
income, and the monthly debt payment implied by debt-to-income. Both use only
the applicant's own values, so they learn nothing and cannot leak between
periods. One sklearn Pipeline holds every learned step, so the whole chain is
refitted as a unit inside each time fold. Training years only; 2015 locked.
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import TRAIN_LAST_YEAR
from src.leakage import FEATURES
from src.ratios import RATIOS, RatioFeatures
from src.scorecard import keep_trial
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set, time_folds
from src.woe import CATEGORICAL, NUMERIC, WoEBinner

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
# The 7 features of D-013, kept fixed so this experiment can be re-run as recorded.
SCORECARD = ["fico_n", "dti_n", "revenue", "loan_amnt", "purpose", "home_ownership_n", "emp_length"]


def scorecard_pipeline(features: list) -> Pipeline:
    numeric = [f for f in features if f in NUMERIC + RATIOS]
    categorical = [f for f in features if f in CATEGORICAL]
    return Pipeline([
        ("ratios", RatioFeatures()),
        ("woe", WoEBinner(numeric=numeric, categorical=categorical)),
        ("model", LogisticRegression(alpha=0.0, max_iter=1000)),
    ])


def cross_validate(df: pd.DataFrame, y: pd.Series, feature_sets: dict) -> pd.DataFrame:
    rows = []
    for fold in time_folds(df["issue_d"]):
        X_train, X_valid = df.loc[fold.train, FEATURES], df.loc[fold.valid, FEATURES]
        for name, features in feature_sets.items():
            pipe = scorecard_pipeline(features).fit(X_train, y[fold.train])
            scores = metric_set(y[fold.valid], pipe.predict_proba(X_valid)[:, 1])
            rows.append({"features": name, "fold": fold.name, **scores,
                         "signs_ok": bool((pipe["model"].coef_ < 0).all())})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    # Information value of the ratios on the training years.
    ratio_binner = WoEBinner(numeric=RATIOS, categorical=[]).fit(RatioFeatures().transform(df[FEATURES]), y)
    iv = ratio_binner.information_value().round(4)
    tables = pd.concat([t.reset_index(names="bin").assign(feature=f) for f, t in ratio_binner.tables_.items()])
    tables = tables[["feature", "bin", "loans", "default_rate_pct", "share_pct", "woe"]].round(3)

    sets = {
        "scorecard": SCORECARD,
        "scorecard+loan_to_income": SCORECARD + ["loan_to_income"],
        "scorecard+monthly_debt": SCORECARD + ["monthly_debt"],
        "lti_instead_of_loan_amnt": [f for f in SCORECARD if f != "loan_amnt"] + ["loan_to_income"],
        "lti_instead_of_loan_and_income": [f for f in SCORECARD if f not in ("loan_amnt", "revenue")]
        + ["loan_to_income"],
    }
    cv = cross_validate(df, y, sets)
    base = cv[cv["features"] == "scorecard"].set_index("fold")
    trial = []
    for name in sets:
        if name == "scorecard":
            continue
        run = cv[cv["features"] == name].set_index("fold")
        gains = run["gini"] - base["gini"]
        trial.append({"features": name, "gini_gain_mean": round(gains.mean(), 4),
                      "folds_improved": int((gains > 0).sum()), "signs_ok": bool(run["signs_ok"].all()),
                      "passes_d012_rule": keep_trial(gains, run["signs_ok"])})
    trial = pd.DataFrame(trial)

    TABLES.mkdir(parents=True, exist_ok=True)
    cv.round(4).to_csv(TABLES / "features_cv.csv", index=False)
    trial.to_csv(TABLES / "features_trial.csv", index=False)
    tables.to_csv(TABLES / "ratio_woe_tables.csv", index=False)

    start_experiment()
    for name, features in sets.items():
        log_cv_run(f"features_{name}", {"model": "woe_logistic_pipeline", "features": ",".join(features),
                                        "folds": "D-011", "binning": "D-012"}, cv[cv["features"] == name])

    summary = cv.groupby("features", sort=False)[["gini", "ks", "brier"]].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    with pd.option_context("display.width", 160):
        print(f"Ratio features, training loans 2012-{TRAIN_LAST_YEAR}; 2015 locked.\n")
        print("Information value of the ratios (training):")
        print(iv.to_string())
        print("\nWoE bins of the ratios:")
        print(tables.to_string(index=False))
        print("\nPipeline cross-validated on the 4 time folds (D-013 scorecard: Gini 0.2806):")
        print(summary.to_string())
        print(f"\nPipeline reproduces D-013: {abs(base['gini'].mean() - 0.2806) < 0.0005}")
        print("\nAgainst the 7-feature scorecard (D-012 rule: gain on average and in 3 of 4 folds, right signs):")
        print(trial.to_string(index=False))
    print("\nSaved reports/tables/features_cv.csv, features_trial.csv and ratio_woe_tables.csv; runs logged in MLflow")


if __name__ == "__main__":
    main()
