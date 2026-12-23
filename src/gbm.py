"""Gradient boosting challengers: XGBoost and LightGBM on the scorecard's folds and metrics.

Why: a boosted tree model can find non-linear effects and interactions that a WoE
scorecard cannot, so it is the natural challenger. To make the comparison fair it
gets the same 6 features as the scorecard (D-014), the same time folds (D-011)
and the same metrics. Each model is run without and with class weights, to see
what weighting does to ranking (Gini, KS) and to probability quality (Brier, mean PD).
Settings are fixed and deliberately plain; tuning comes later. Seeds are fixed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TRAIN_LAST_YEAR
from src.leakage import FEATURES
from src.ratios import RatioFeatures
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set, time_folds

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

SEED = 42
NUMERIC = ["fico_n", "dti_n", "loan_to_income"]
CATEGORICAL = ["purpose", "home_ownership_n"]
GBM_FEATURES = NUMERIC + CATEGORICAL + ["emp_ni"]  # same information as the scorecard (D-014)

COMMON = {"n_estimators": 400, "learning_rate": 0.05, "subsample": 0.8,
          "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": SEED, "n_jobs": -1}
XGB_PARAMS = {**COMMON, "max_depth": 4, "min_child_weight": 50, "tree_method": "hist",
              "enable_categorical": True, "max_cat_to_onehot": 1, "eval_metric": "logloss"}
LGB_PARAMS = {**COMMON, "num_leaves": 15, "min_child_samples": 200, "subsample_freq": 1,
              "verbosity": -1}


def gbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The 6 model inputs: ratios built per application, categories kept as pandas categories."""
    X = RatioFeatures().transform(df[FEATURES])
    out = X[NUMERIC].copy()
    for col in CATEGORICAL:
        out[col] = X[col].astype("category")
    out["emp_ni"] = (X["emp_length"].astype(str) == "NI").astype(int)
    return out[GBM_FEATURES]


def positive_weight(y: pd.Series) -> float:
    """Class weight for defaults: goods per bad, so both classes carry equal total weight."""
    return float((y == 0).sum() / (y == 1).sum())


def make_model(kind: str, weighted: bool, y_train: pd.Series):
    # Imported here so modules that only need gbm_frame (the network) do not load two OpenMP runtimes.
    import lightgbm as lgb
    import xgboost as xgb

    weight = positive_weight(y_train) if weighted else 1.0
    if kind == "xgboost":
        return xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=weight)
    if kind == "lightgbm":
        return lgb.LGBMClassifier(**LGB_PARAMS, scale_pos_weight=weight)
    raise ValueError(kind)


def cross_validate(df: pd.DataFrame, y: pd.Series, kinds=("xgboost", "lightgbm"),
                   weightings=(False, True)) -> pd.DataFrame:
    X = gbm_frame(df)
    rows = []
    for fold in time_folds(df["issue_d"]):
        y_train, y_valid = y.iloc[fold.train], y.iloc[fold.valid]
        for kind in kinds:
            for weighted in weightings:
                model = make_model(kind, weighted, y_train).fit(X.iloc[fold.train], y_train)
                p = model.predict_proba(X.iloc[fold.valid])[:, 1]
                rows.append({"model": kind, "class_weights": weighted, "fold": fold.name,
                             **metric_set(y_valid, p),
                             "mean_pd": float(p.mean()), "default_rate": float(y_valid.mean())})
    return pd.DataFrame(rows)


def summarise(cv: pd.DataFrame, scorecard_cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread per model, with the D-014 scorecard on the same folds as the first row."""
    sc = scorecard_cv[scorecard_cv["features"] == "final"].assign(model="scorecard", class_weights=False)
    cols = ["gini", "ks", "pr_auc", "brier"]
    both = pd.concat([sc[["model", "class_weights", "fold"] + cols], cv], ignore_index=True)
    out = both.groupby(["model", "class_weights"], sort=False).agg(
        **{f"{c}_mean": (c, "mean") for c in cols}, gini_std=("gini", "std"),
        mean_pd=("mean_pd", "mean"), default_rate=("default_rate", "mean"))
    base = both[both["model"] == "scorecard"].set_index("fold")["gini"]
    gains = both.set_index("fold").groupby(["model", "class_weights"], sort=False)["gini"].apply(
        lambda g: pd.Series({"gini_gain": (g - base).mean(), "folds_better": int((g > base).sum())}))
    return out.join(gains.unstack()).reset_index()


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    cv = cross_validate(df, y)
    summary = summarise(cv, pd.read_csv(TABLES / "scorecard_cv.csv"))

    TABLES.mkdir(parents=True, exist_ok=True)
    cv.round(4).to_csv(TABLES / "gbm_cv.csv", index=False)
    summary.round(4).to_csv(TABLES / "gbm_summary.csv", index=False)

    start_experiment()
    for (kind, weighted), runs in cv.groupby(["model", "class_weights"]):
        params = {**(XGB_PARAMS if kind == "xgboost" else LGB_PARAMS), "model": kind,
                  "class_weights": weighted, "features": ",".join(GBM_FEATURES)}
        log_cv_run(f"{kind}_{'weighted' if weighted else 'unweighted'}", params, runs,
                   [TABLES / "gbm_summary.csv"])

    pd.set_option("display.width", 200)
    print(f"Gradient boosting on the {len(time_folds(df['issue_d']))} time folds, "
          f"training loans 2012-{TRAIN_LAST_YEAR}; 2015 locked.")
    print(f"Features: {', '.join(GBM_FEATURES)}\n")
    print("Gini by fold:")
    print(cv.pivot_table(index="fold", columns=["model", "class_weights"], values="gini").round(4))
    print("\nAgainst the D-014 scorecard (mean of 4 folds):")
    print(summary.round(4).to_string(index=False))
    print("\nSaved reports/tables/gbm_cv.csv and gbm_summary.csv; runs logged in MLflow")


if __name__ == "__main__":
    main()
