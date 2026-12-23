"""Tune the XGBoost challenger with Optuna and add monotonic constraints.

Why: the untuned challenger beat the scorecard by only +0.007 Gini (D-015), so it
is worth knowing how much tuning adds. Monotonic constraints make the model
behave like the scorecard where the direction is known (a higher FICO can never
raise the PD), which keeps it explainable and stable on new data.

Tuning uses the first three time folds only; the last fold (2014 H2) is never
seen by the search and serves as a held-out check against over-tuning. The 2015
out-of-time year stays locked. Seeds are fixed, so the search is reproducible.
"""
import json
from pathlib import Path

import optuna
import pandas as pd
import xgboost as xgb

from src.config import TRAIN_LAST_YEAR
from src.gbm import GBM_FEATURES, SEED, XGB_PARAMS, gbm_frame
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set, time_folds

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

N_TRIALS = 30
# Direction of each feature's effect on PD: -1 falls, +1 rises, 0 free (categories).
MONOTONE = {"fico_n": -1, "dti_n": 1, "loan_to_income": 1,
            "purpose": 0, "home_ownership_n": 0, "emp_ni": 1}


def constraints() -> str:
    """XGBoost's format: one sign per feature, in the order of the columns."""
    return "(" + ",".join(str(MONOTONE[f]) for f in GBM_FEATURES) + ")"


def model(params: dict, monotone: bool) -> xgb.XGBClassifier:
    extra = {"monotone_constraints": constraints()} if monotone else {}
    return xgb.XGBClassifier(**{**XGB_PARAMS, **params, **extra})


def evaluate(X, y, folds, params: dict, monotone: bool) -> pd.DataFrame:
    rows = []
    for fold in folds:
        m = model(params, monotone).fit(X.iloc[fold.train], y.iloc[fold.train])
        p = m.predict_proba(X.iloc[fold.valid])[:, 1]
        rows.append({"fold": fold.name, **metric_set(y.iloc[fold.valid], p), "mean_pd": float(p.mean())})
    return pd.DataFrame(rows)


def search_space(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "min_child_weight": trial.suggest_float("min_child_weight", 10, 500, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)
    X = gbm_frame(df)
    folds = time_folds(df["issue_d"])
    search_folds, held_out = folds[:-1], folds[-1]

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: evaluate(X, y, search_folds, search_space(t), True)["gini"].mean(),
                   n_trials=N_TRIALS)
    best = study.best_params

    runs = {
        "xgboost_default": ({}, False),
        "xgboost_default_monotone": ({}, True),
        "xgboost_tuned_monotone": (best, True),
    }
    cv = pd.concat([evaluate(X, y, folds, p, mono).assign(model=name)
                    for name, (p, mono) in runs.items()], ignore_index=True)
    sc = pd.read_csv(TABLES / "scorecard_cv.csv")
    sc = sc[sc["features"] == "final"].assign(model="scorecard")
    both = pd.concat([sc[["model", "fold", "gini", "ks", "pr_auc", "brier"]], cv], ignore_index=True)
    held = both[both["fold"] == held_out.name].set_index("model")["gini"].rename("gini_held_out")
    summary = (both.groupby("model", sort=False)
               .agg(gini_mean=("gini", "mean"), gini_std=("gini", "std"), ks_mean=("ks", "mean"),
                    brier_mean=("brier", "mean"), mean_pd=("mean_pd", "mean"))
               .join(held).reset_index())

    TABLES.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(TABLES / "tune_trials.csv", index=False)
    summary.round(4).to_csv(TABLES / "tune_summary.csv", index=False)
    (TABLES / "tuned_params.json").write_text(json.dumps(best, indent=2))

    start_experiment()
    for name, (p, mono) in runs.items():
        log_cv_run(name, {**XGB_PARAMS, **p, "monotone": mono, "features": ",".join(GBM_FEATURES)},
                   cv[cv["model"] == name], [TABLES / "tune_summary.csv", TABLES / "tuned_params.json"])

    pd.set_option("display.width", 200)
    print(f"Optuna search: {N_TRIALS} trials on folds {search_folds[0].name} .. {search_folds[-1].name}; "
          f"{held_out.name} held out; 2015 locked.")
    print(f"Monotone constraints: {MONOTONE}")
    print(f"Best search Gini (3 folds): {study.best_value:.4f}")
    print("Best parameters:", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    print("\nAll 4 folds, and the held-out fold alone:")
    print(summary.round(4).to_string(index=False))
    print("\nSaved reports/tables/tune_trials.csv, tune_summary.csv and tuned_params.json; runs logged in MLflow")


if __name__ == "__main__":
    main()
