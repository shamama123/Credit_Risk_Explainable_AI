"""Time-based validation folds and the metric set, training years only.

Why: a credit model scores applications that arrive after it was built, so every
fold trains on loans issued earlier and validates on loans issued later. A random
split would mix future loans into training and overstate performance. The 2015
out-of-time test is never read here (D-002); it is opened once, for the final evaluation.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from src.config import TRAIN_LAST_YEAR

FIRST_VALIDATION = "2013-01-01"  # 2012 alone is the first training window
STEP_MONTHS = 6                  # each fold validates on the next half-year


@dataclass
class Fold:
    name: str
    train: np.ndarray  # row positions
    valid: np.ndarray


def time_folds(issue_d: pd.Series, first_validation: str = FIRST_VALIDATION,
               step_months: int = STEP_MONTHS, last_year: int = TRAIN_LAST_YEAR) -> list:
    """Expanding window: train on every loan issued before the cut, validate on the next step."""
    end = pd.Timestamp(f"{last_year + 1}-01-01")
    if issue_d.max() >= end:
        raise ValueError(f"loans issued after {last_year} reached the folds; the test year stays locked")
    dates = issue_d.to_numpy()
    folds = []
    start = pd.Timestamp(first_validation)
    while start < end:
        stop = start + pd.DateOffset(months=step_months)
        last_month = stop - pd.DateOffset(months=1)
        fold = Fold(
            name=f"{start:%Y-%m} to {last_month:%Y-%m}",
            train=np.flatnonzero(dates < start),
            valid=np.flatnonzero((dates >= start) & (dates < stop)),
        )
        if len(fold.train) == 0 or len(fold.valid) == 0:
            raise ValueError(f"fold {fold.name} has no training or no validation loans")
        folds.append(fold)
        start = stop
    return folds


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: largest gap between the score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metric_set(y, p) -> dict:
    """Ranking (ROC-AUC, Gini, PR-AUC, KS) and probability quality (Brier)."""
    auc = roc_auc_score(y, p)
    return {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "pr_auc": average_precision_score(y, p),
        "ks": ks_statistic(y, p),
        "brier": brier_score_loss(y, p),
    }
