"""SHAP explanations for the champion model (D-019), compared with the scorecard.

Why: reason codes need, for every applicant, how much each feature pushed the PD up
or down. For tree models SHAP values can be computed exactly (TreeSHAP); XGBoost
does this itself with pred_contribs=True, so no extra package is needed. Values are
in log-odds of default and are multiplied by the Platt slope (D-018), so they add up
to the calibrated log-odds. The scorecard's own contribution per feature is its
coefficient times the WoE value, centred on the training average.

Checks: contributions add up to the model output; the direction of each constrained
feature matches D-016; both models agree on what drives risk. Explanations are
computed on a fixed sample of the 2015 loans; the models are not changed (D-019).
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.calibrate import Platt, split_newest  # noqa: E402
from src.config import TRAIN_LAST_YEAR  # noqa: E402
from src.features import scorecard_pipeline  # noqa: E402
from src.gbm import GBM_FEATURES, SEED, gbm_frame  # noqa: E402
from src.leakage import FEATURES  # noqa: E402
from src.scorecard import CORE, TRIAL  # noqa: E402
from src.tune import MONOTONE  # noqa: E402
from src.tune import model as xgb_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

SAMPLE = 50_000
LABELS = {"fico_n": "Credit score (FICO)", "dti_n": "Debt-to-income ratio", "loan_to_income": "Loan-to-income ratio",
          "purpose": "Loan purpose", "home_ownership_n": "Home ownership", "emp_ni": "Employment length not given"}
SCORECARD_TO_GBM = {"emp_length": "emp_ni"}


def tree_shap(booster: xgb.XGBClassifier, X: pd.DataFrame, scale: float = 1.0) -> pd.DataFrame:
    """Exact TreeSHAP in log-odds; the last column is the base value."""
    contribs = booster.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    return pd.DataFrame(contribs * scale, columns=list(X.columns) + ["base"], index=X.index)


def scorecard_contributions(pipe, X_train: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Coefficient x (WoE - training mean WoE): each feature's push on the log-odds of default."""
    woe_train, woe = pipe[:-1].transform(X_train), pipe[:-1].transform(X)
    coef = pipe["model"].coef_[0]
    out = (woe - woe_train.mean()) * coef
    return out.rename(columns=SCORECARD_TO_GBM)


def direction_check(X: pd.DataFrame, shap: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between a feature and its SHAP value must have the constrained sign."""
    rows = []
    for feature, sign in MONOTONE.items():
        if sign == 0:
            continue
        rho = pd.Series(X[feature].to_numpy(dtype=float)).corr(pd.Series(shap[feature].to_numpy()), method="spearman")
        ok = None if np.isnan(rho) else bool(np.sign(rho) == sign)  # None: feature constant in the sample
        rows.append({"feature": feature, "constraint": sign, "spearman": rho, "ok": ok})
    return pd.DataFrame(rows)


def importance(contribs: pd.DataFrame, features: list) -> pd.Series:
    return contribs[features].abs().mean()


def top_adverse(contribs: pd.DataFrame, features: list) -> pd.Series:
    """The feature that raises the PD the most for each applicant."""
    return contribs[features].idxmax(axis=1)


def plot_importance(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("xgboost_shap")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(y + 0.2, t["xgboost_shap"], height=0.38, color="#257de0", label="XGBoost (SHAP)")
    ax.barh(y - 0.2, t["scorecard"], height=0.38, color="#f47230", label="Scorecard (coefficient x WoE)")
    ax.set_yticks(y, [LABELS[f] for f in t.index])
    ax.set_xlabel("Mean absolute push on the log-odds of default")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("What drives the predicted PD, 2015 sample", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR + 1].reset_index(drop=True)
    y = df["Default"].astype(int)
    years = df["issue_d"].dt.year.to_numpy()
    train_idx = np.flatnonzero(years <= TRAIN_LAST_YEAR)
    test_idx = np.random.default_rng(SEED).choice(np.flatnonzero(years == TRAIN_LAST_YEAR + 1), SAMPLE, replace=False)
    fit_idx, cal_idx = split_newest(train_idx, df["issue_d"].to_numpy())

    X = gbm_frame(df)
    booster = xgb_model({}, monotone=True).fit(X.iloc[fit_idx], y.iloc[fit_idx])
    platt = Platt().fit(booster.predict_proba(X.iloc[cal_idx])[:, 1], y.iloc[cal_idx])
    slope = float(platt.lr_.coef_[0, 0])
    shap = tree_shap(booster, X.iloc[test_idx], scale=slope)

    margin = booster.predict(X.iloc[test_idx], output_margin=True) * slope
    additivity = float(np.abs(shap.sum(axis=1) - margin).max())

    pipe = scorecard_pipeline(CORE + TRIAL).fit(df.loc[fit_idx, FEATURES], y.iloc[fit_idx])
    sc = scorecard_contributions(pipe, df.loc[fit_idx, FEATURES], df.loc[test_idx, FEATURES])

    table = pd.DataFrame({"xgboost_shap": importance(shap, GBM_FEATURES), "scorecard": importance(sc, GBM_FEATURES)})
    table["xgboost_share"] = table["xgboost_shap"] / table["xgboost_shap"].sum()
    table["scorecard_share"] = table["scorecard"] / table["scorecard"].sum()
    table = table.sort_values("xgboost_shap", ascending=False)
    directions = direction_check(X.iloc[test_idx], shap)
    agree = float((top_adverse(shap, GBM_FEATURES) == top_adverse(sc, GBM_FEATURES)).mean())
    top_counts = top_adverse(shap, GBM_FEATURES).map(LABELS).value_counts(normalize=True)

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table.round(4).rename(index=LABELS).to_csv(TABLES / "shap_importance.csv", index_label="feature")
    directions.round(4).to_csv(TABLES / "shap_directions.csv", index=False)
    plot_importance(table, FIGURES / "shap_importance.png")

    pd.set_option("display.width", 200)
    print(f"Exact TreeSHAP for the champion (D-019) on {SAMPLE:,} sampled 2015 loans; Platt slope {slope:.3f}.\n")
    print(f"Additivity: largest gap between summed contributions and model output = {additivity:.2e}\n")
    print("Mean absolute contribution (log-odds of default):")
    print(table.rename(index=LABELS).round(4).to_string())
    print("\nDirection of constrained features (Spearman of value vs SHAP):")
    print(directions.round(4).to_string(index=False))
    print(f"\nTop adverse factor is the same in both models for {agree:.1%} of applicants.")
    print("Most common top adverse factor (XGBoost):")
    print(top_counts.round(3).to_string())
    print("\nSaved reports/tables/shap_importance.csv, shap_directions.csv and reports/figures/shap_importance.png")


if __name__ == "__main__":
    main()
