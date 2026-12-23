"""Calibration: do the predicted PDs match observed default rates, and does a mapping help?

Why: expected loss, pricing and the cut-off use the PD itself, not just the ranking.
For each time fold the model is trained on the older 90% of the fold's training
loans; the newest 10% is the calibration set. Three versions of each model are
scored on the validation half-year: raw, Platt scaling (a logistic map on the
log-odds) and isotonic regression (a monotone step map). Models: the scorecard
(D-014) and constrained XGBoost (D-016). Training years only; 2015 stays locked.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import TRAIN_LAST_YEAR  # noqa: E402
from src.features import scorecard_pipeline  # noqa: E402
from src.gbm import gbm_frame  # noqa: E402
from src.leakage import FEATURES  # noqa: E402
from src.scorecard import CORE, TRIAL  # noqa: E402
from src.tracking import log_cv_run, start_experiment  # noqa: E402
from src.tune import model as xgb_model  # noqa: E402
from src.validation import metric_set, time_folds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

CALIBRATION_SHARE = 0.1
N_BINS = 10
EPS = 1e-6
COLOURS = {"raw": "#257de0", "platt": "#f47230", "isotonic": "#00b894"}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Platt:
    """Logistic regression of the outcome on the model's log-odds."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(alpha=0.0).fit(logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.lr_.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    """Monotone step function from predicted to observed default rate."""

    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.iso_.predict(p)


def split_newest(train_idx: np.ndarray, dates: np.ndarray, share: float = CALIBRATION_SHARE):
    """Older rows fit the model; the newest share of the training window calibrates it."""
    order = train_idx[np.argsort(dates[train_idx], kind="stable")]
    cut = int(len(order) * (1 - share))
    return order[:cut], order[cut:]


def calibration_stats(y, p, n_bins: int = N_BINS) -> dict:
    """Level (mean PD vs default rate), expected calibration error over PD deciles, slope and intercept."""
    y, p = np.asarray(y), np.asarray(p)
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    frame = pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin").agg(n=("y", "size"), obs=("y", "mean"),
                                                                         pred=("p", "mean"))
    ece = float((frame["n"] * (frame["obs"] - frame["pred"]).abs()).sum() / len(y))
    fit = LogisticRegression(alpha=0.0).fit(logit(p).reshape(-1, 1), y)
    return {"mean_pd": float(p.mean()), "default_rate": float(y.mean()), "ece": ece,
            "slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def reliability(y, p, n_bins: int = N_BINS) -> pd.DataFrame:
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    return pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"))


def fitted_models(df: pd.DataFrame, y: pd.Series, fit_idx: np.ndarray):
    scorecard = scorecard_pipeline(CORE + TRIAL).fit(df.loc[fit_idx, FEATURES], y.iloc[fit_idx])
    X = gbm_frame(df)
    booster = xgb_model({}, monotone=True).fit(X.iloc[fit_idx], y.iloc[fit_idx])
    return {
        "scorecard": lambda idx: scorecard.predict_proba(df.loc[idx, FEATURES])[:, 1],
        "xgboost_monotone": lambda idx: booster.predict_proba(X.iloc[idx])[:, 1],
    }


def cross_validate(df: pd.DataFrame, y: pd.Series):
    dates = df["issue_d"].to_numpy()
    rows, curves = [], {}
    folds = time_folds(df["issue_d"])
    for fold in folds:
        fit_idx, cal_idx = split_newest(fold.train, dates)
        for name, predict in fitted_models(df, y, fit_idx).items():
            p_cal, p_valid = predict(cal_idx), predict(fold.valid)
            versions = {"raw": p_valid,
                        "platt": Platt().fit(p_cal, y.iloc[cal_idx]).predict(p_valid),
                        "isotonic": Isotonic().fit(p_cal, y.iloc[cal_idx]).predict(p_valid)}
            y_valid = y.iloc[fold.valid].to_numpy()
            for method, p in versions.items():
                rows.append({"model": name, "method": method, "fold": fold.name,
                             **metric_set(y_valid, p), **calibration_stats(y_valid, p)})
                if fold is folds[-1]:
                    curves[(name, method)] = reliability(y_valid, p)
    return pd.DataFrame(rows), curves, folds[-1].name


def plot(curves: dict, fold_name: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    titles = {"scorecard": "Scorecard", "xgboost_monotone": "XGBoost (monotone)"}
    for ax, name in zip(axes, titles):
        ax.plot([0, 0.5], [0, 0.5], color="#a0a0a0", linewidth=1, zorder=1)
        for method, colour in COLOURS.items():
            c = curves[(name, method)]
            ax.plot(c["pred"], c["obs"], color=colour, linewidth=2, marker="o", markersize=5, label=method, zorder=2)
        ax.set_title(titles[name], fontsize=11, loc="left")
        ax.set_xlabel("Mean predicted PD (decile)")
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 0.5)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed default rate")
    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Reliability on {fold_name}; the grey line is perfect calibration", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    cv, curves, last_fold = cross_validate(df, y)
    summary = (cv.groupby(["model", "method"], sort=False)
                 [["gini", "brier", "ece", "mean_pd", "default_rate", "slope", "intercept"]].mean().reset_index())

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    cv.round(4).to_csv(TABLES / "calibration_cv.csv", index=False)
    summary.round(4).to_csv(TABLES / "calibration_summary.csv", index=False)
    plot(curves, last_fold, FIGURES / "calibration_reliability.png")
    start_experiment()
    for (name, method), part in cv.groupby(["model", "method"], sort=False):
        log_cv_run(f"calibration_{name}_{method}", {"calibration_share": CALIBRATION_SHARE, "bins": N_BINS},
                   part, [TABLES / "calibration_summary.csv"])

    pd.set_option("display.width", 200)
    print(f"Calibration on the 4 time folds (model on the older 90% of each training window, "
          f"map on the newest 10%); 2015 locked.\n")
    print(cv[["model", "method", "fold", "brier", "ece", "mean_pd", "default_rate"]].round(4).to_string(index=False))
    print("\nMeans of 4 folds:")
    print(summary.round(4).to_string(index=False))
    print("\nSaved reports/tables/calibration_cv.csv, calibration_summary.csv and "
          "reports/figures/calibration_reliability.png; runs logged in MLflow")


if __name__ == "__main__":
    main()
