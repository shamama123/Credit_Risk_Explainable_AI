"""A small neural network (PyTorch) as the third challenger, on the same folds and metrics.

Why: the plan compares a classic scorecard, boosted trees and a neural network on
identical information. The network gets the same 6 features (D-014), preprocessed
inside each fold: numeric inputs standardised (loan-to-income on a log scale),
categories one-hot encoded. Early stopping uses the most recent 10% of each
fold's training loans, never the validation half-year. Training is unweighted
(D-015) and every seed is fixed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

from src.config import TRAIN_LAST_YEAR
from src.gbm import CATEGORICAL, GBM_FEATURES, SEED, gbm_frame
from src.tracking import log_cv_run, start_experiment
from src.validation import metric_set, time_folds

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

SETTINGS = {"hidden": (32, 16), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4,
            "batch_size": 1024, "max_epochs": 30, "patience": 3, "early_stop_share": 0.1}


def preprocessor() -> ColumnTransformer:
    """Fitted on training rows only, inside each fold; a missing number takes the training median."""
    return ColumnTransformer([
        ("plain", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["fico_n", "dti_n"]),
        ("log", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler()),
         ["loan_to_income"]),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("flag", "passthrough", ["emp_ni"]),
    ])


def network(n_inputs: int, hidden=(32, 16), dropout: float = 0.1) -> nn.Sequential:
    layers, width = [], n_inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 1))


class MLPClassifier:
    """Minimal fit / predict_proba wrapper so the network is used like the other models."""

    def __init__(self, **settings):
        self.settings = {**SETTINGS, **settings}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MLPClassifier":
        s = self.settings
        torch.manual_seed(SEED)
        cut = int(len(X) * (1 - s["early_stop_share"]))  # rows are in issue order: the tail is the most recent
        self.prep_ = preprocessor().fit(X.iloc[:cut])
        xt = torch.tensor(self.prep_.transform(X.iloc[:cut]), dtype=torch.float32)
        yt = torch.tensor(y.iloc[:cut].to_numpy(), dtype=torch.float32)
        xs = torch.tensor(self.prep_.transform(X.iloc[cut:]), dtype=torch.float32)
        ys = torch.tensor(y.iloc[cut:].to_numpy(), dtype=torch.float32)

        self.net_ = network(xt.shape[1], s["hidden"], s["dropout"])
        opt = torch.optim.Adam(self.net_.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(SEED)
        best, wait, self.epochs_ = np.inf, 0, 0
        best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
        for epoch in range(s["max_epochs"]):
            self.net_.train()
            for idx in torch.randperm(len(xt), generator=gen).split(s["batch_size"]):
                opt.zero_grad()
                loss_fn(self.net_(xt[idx]).squeeze(1), yt[idx]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                stop_loss = loss_fn(self.net_(xs).squeeze(1), ys).item()
            if stop_loss < best - 1e-5:
                best, wait, self.epochs_ = stop_loss, 0, epoch + 1
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= s["patience"]:
                    break
        self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.net_.eval()
        with torch.no_grad():
            x = torch.tensor(self.prep_.transform(X), dtype=torch.float32)
            p = torch.sigmoid(self.net_(x).squeeze(1)).numpy()
        return np.column_stack([1 - p, p])


def cross_validate(df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    X = gbm_frame(df)
    rows = []
    for fold in time_folds(df["issue_d"]):
        m = MLPClassifier().fit(X.iloc[fold.train], y.iloc[fold.train])
        p = m.predict_proba(X.iloc[fold.valid])[:, 1]
        rows.append({"model": "mlp", "fold": fold.name, **metric_set(y.iloc[fold.valid], p),
                     "mean_pd": float(p.mean()), "default_rate": float(y.iloc[fold.valid].mean()),
                     "epochs": m.epochs_})
    return pd.DataFrame(rows)


def main() -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    df = pd.read_parquet(CLEAN)
    df = df.sort_values("issue_d", kind="stable")
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    cv = cross_validate(df, y)
    sc = pd.read_csv(TABLES / "scorecard_cv.csv")
    sc = sc[sc["features"] == "final"].set_index("fold")["gini"]
    cv["gini_gain_vs_scorecard"] = cv["gini"] - cv["fold"].map(sc)

    tune = pd.read_csv(TABLES / "tune_summary.csv").set_index("model")
    summary = pd.DataFrame([
        {"model": "scorecard (D-014)", "gini_mean": sc.mean(), "ks_mean": tune.loc["scorecard", "ks_mean"],
         "brier_mean": tune.loc["scorecard", "brier_mean"], "mean_pd": np.nan},
        {"model": "xgboost monotone (D-016)", "gini_mean": tune.loc["xgboost_default_monotone", "gini_mean"],
         "ks_mean": tune.loc["xgboost_default_monotone", "ks_mean"],
         "brier_mean": tune.loc["xgboost_default_monotone", "brier_mean"],
         "mean_pd": tune.loc["xgboost_default_monotone", "mean_pd"]},
        {"model": "mlp", "gini_mean": cv["gini"].mean(), "ks_mean": cv["ks"].mean(),
         "brier_mean": cv["brier"].mean(), "mean_pd": cv["mean_pd"].mean()},
    ])

    TABLES.mkdir(parents=True, exist_ok=True)
    cv.round(4).to_csv(TABLES / "mlp_cv.csv", index=False)
    summary.round(4).to_csv(TABLES / "mlp_summary.csv", index=False)
    start_experiment()
    log_cv_run("mlp", {**SETTINGS, "features": ",".join(GBM_FEATURES)}, cv, [TABLES / "mlp_summary.csv"])

    pd.set_option("display.width", 200)
    print(f"PyTorch MLP {SETTINGS['hidden']} on the 4 time folds, training loans 2012-{TRAIN_LAST_YEAR}; 2015 locked.\n")
    print(cv[["fold", "gini", "gini_gain_vs_scorecard", "ks", "brier", "mean_pd", "default_rate", "epochs"]]
          .round(4).to_string(index=False))
    print("\nMeans of 4 folds:")
    print(summary.round(4).to_string(index=False))
    print("\nSaved reports/tables/mlp_cv.csv and mlp_summary.csv; run logged in MLflow")


if __name__ == "__main__":
    main()
