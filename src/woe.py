"""Weight-of-evidence (WoE) binning and information value (IV), fitted on training loans only.

Why: a scorecard needs each feature as a few bins whose risk moves in one
direction, so every point in the final score can be explained ("income below
34,000 costs 20 points"). WoE puts every bin on one scale, the log of goods
to bads compared with the whole book; IV sums how far a feature's bins move
from the average. The binner follows the fit/transform pattern of the Cleaner
(D-009), so bins learned on one period can be applied to a later one.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.clean import FALLBACK
from src.config import TRAIN_LAST_YEAR
from src.leakage import FEATURES
from src.validation import time_folds

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
CATEGORICAL = list(FALLBACK)
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
# Unordered levels with no trend except one level: bin as that level versus the rest (D-012).
FLAGS = {"emp_length": "NI"}


def iv_strength(iv: float) -> str:
    """Common rule of thumb in credit scoring."""
    if iv < 0.02:
        return "not useful"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious"


def summarise(bins: pd.Series, y: pd.Series, smoothing: float = 0.5) -> pd.DataFrame:
    """Goods, bads, WoE and IV contribution per bin. WoE > 0 means safer than average."""
    table = y.groupby(bins, observed=True).agg(loans="size", defaults="sum")
    goods = table["loans"] - table["defaults"]
    dist_good = (goods + smoothing) / (goods.sum() + smoothing * len(table))
    dist_bad = (table["defaults"] + smoothing) / (table["defaults"].sum() + smoothing * len(table))
    table["default_rate_pct"] = 100 * table["defaults"] / table["loans"]
    table["share_pct"] = 100 * table["loans"] / table["loans"].sum()
    table["woe"] = np.log(dist_good / dist_bad)
    table["iv_part"] = (dist_good - dist_bad) * table["woe"]
    return table


def merge_small(edges: np.ndarray, x: pd.Series, min_share: float) -> np.ndarray:
    """Remove edges until every numeric bin holds at least min_share of the loans."""
    while len(edges) > 2:
        counts = pd.cut(x, edges).value_counts(sort=False).to_numpy()
        i = int(np.argmin(counts))
        if counts[i] >= min_share * len(x):
            break
        # merge with the smaller neighbour: drop the edge between them
        right = i == 0 or (i < len(counts) - 1 and counts[i + 1] < counts[i - 1])
        edges = np.delete(edges, i + 1 if right else i)
    return edges


def monotonic_edges(x: pd.Series, y: pd.Series, n_initial: int, min_share: float) -> np.ndarray:
    """Quantile bins, then merge neighbours until the default rate only rises or only falls."""
    inner = np.unique(np.quantile(x, np.linspace(0, 1, n_initial + 1)))[1:-1]
    edges = merge_small(np.concatenate([[-np.inf], inner, [np.inf]]), x, min_share)
    if len(edges) == 2:
        return edges  # one bin: the feature has no usable spread
    increasing = np.corrcoef(x, y)[0, 1] > 0
    while len(edges) > 2:
        rate = y.groupby(pd.cut(x, edges), observed=True).mean().to_numpy()
        steps = np.diff(rate)
        wrong = np.flatnonzero(steps < 0) if increasing else np.flatnonzero(steps > 0)
        if len(wrong) == 0:
            break
        edges = np.delete(edges, wrong[0] + 1)
    return edges


def categorical_groups(x: pd.Series, y: pd.Series, min_share: float) -> dict:
    """Levels sorted by default rate, neighbours pooled until each group holds min_share."""
    rate = y.groupby(x, observed=True).agg(["mean", "size"]).sort_values("mean")
    groups, current, size = [], [], 0
    for level, row in rate.iterrows():
        current.append(str(level))
        size += row["size"]
        if size >= min_share * len(x):
            groups.append(current)
            current, size = [], 0
    if current:  # a small remainder joins the last group
        if groups:
            groups[-1] += current
        else:
            groups.append(current)
    return {level: " / ".join(group) for group in groups for level in group}


def flag_groups(x: pd.Series, flag: str) -> dict:
    """Two bins: the flagged level, and every other level together."""
    return {level: flag if level == flag else f"not {flag}" for level in x.unique()}


def numeric_label(interval: pd.Interval, fmt: str = ",.0f") -> str:
    if np.isinf(interval.left) and np.isinf(interval.right):
        return "all values"
    if np.isinf(interval.left):
        return f"<= {interval.right:{fmt}}"
    if np.isinf(interval.right):
        return f"> {interval.left:{fmt}}"
    return f"{interval.left:{fmt}} to {interval.right:{fmt}}"


def interval_labels(intervals) -> list:
    """Whole numbers where they tell the bins apart; 4 significant digits for small-scale features (ratios)."""
    labels = [numeric_label(i) for i in intervals]
    if len(set(labels)) < len(labels):
        labels = [numeric_label(i, ".4g") for i in intervals]
    return labels


class WoEBinner(BaseEstimator, TransformerMixin):
    """sklearn-compatible, so it can sit inside a Pipeline and be refitted as one unit per fold."""

    def __init__(self, n_initial: int = 20, min_share: float = 0.05, smoothing: float = 0.5, flags: dict = None,
                 numeric: list = None, categorical: list = None):
        self.n_initial = n_initial
        self.flags = FLAGS if flags is None else flags
        self.numeric = NUMERIC if numeric is None else numeric
        self.categorical = CATEGORICAL if categorical is None else categorical
        self.min_share = min_share
        self.smoothing = smoothing
        self.edges_: dict | None = None
        self.groups_: dict | None = None
        self.tables_: dict | None = None

    def assign(self, feature: str, x: pd.Series) -> pd.Series:
        """Bin of every loan, using the bins learned in fit(); categories keep the bin order."""
        if feature in self.edges_:
            bins = pd.cut(x, self.edges_[feature])
            return bins.cat.rename_categories(interval_labels(bins.cat.categories))
        groups = self.groups_[feature]
        order = list(dict.fromkeys(groups.values())) + ["unseen"]  # low to high default rate
        return pd.Series(pd.Categorical(x.astype(str).map(groups).fillna("unseen"), categories=order),
                         index=x.index)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        y = y.astype(int)
        self.edges_ = {f: monotonic_edges(X[f], y, self.n_initial, self.min_share) for f in self.numeric if f in X}
        self.groups_ = {
            f: flag_groups(X[f].astype(str), self.flags[f]) if f in self.flags
            else categorical_groups(X[f].astype(str), y, self.min_share)
            for f in self.categorical if f in X
        }
        self.tables_ = {f: summarise(self.assign(f, X[f]), y, self.smoothing)
                        for f in [*self.edges_, *self.groups_]}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """WoE value per loan and feature; a category never seen in training gets 0 (average risk)."""
        if self.tables_ is None:
            raise RuntimeError("fit() must run before transform()")
        return pd.DataFrame({
            f: self.assign(f, X[f]).map(table["woe"]).astype(float).fillna(0.0)
            for f, table in self.tables_.items()
        }, index=X.index)

    def information_value(self, X: pd.DataFrame = None, y: pd.Series = None) -> pd.Series:
        """IV per feature: on the training data, or on new data binned with the fitted bins."""
        if X is None:
            return pd.Series({f: t["iv_part"].sum() for f, t in self.tables_.items()})
        y = y.astype(int)
        return pd.Series({f: summarise(self.assign(f, X[f]), y, self.smoothing)["iv_part"].sum()
                          for f in self.tables_})


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR].reset_index(drop=True)
    y = df["Default"].astype(int)

    binner = WoEBinner().fit(df[FEATURES], y)
    tables = pd.concat(
        [t.reset_index(names="bin").assign(feature=f) for f, t in binner.tables_.items()], ignore_index=True
    )
    cols = ["feature", "bin", "loans", "defaults", "default_rate_pct", "share_pct", "woe", "iv_part"]
    tables = tables[cols].round({"default_rate_pct": 2, "share_pct": 1, "woe": 3, "iv_part": 4})

    # IV out of time: bins fitted on each fold's training window, IV measured on its validation half-year.
    by_fold = {}
    for fold in time_folds(df["issue_d"]):
        fold_binner = WoEBinner().fit(df.loc[fold.train, FEATURES], y[fold.train])
        by_fold[fold.name] = fold_binner.information_value(df.loc[fold.valid, FEATURES], y[fold.valid])
    by_fold = pd.DataFrame(by_fold).round(4)

    ranking = pd.DataFrame({"iv_train": binner.information_value().round(4)})
    ranking["bins"] = [len(binner.tables_[f]) for f in ranking.index]
    ranking["strength"] = ranking["iv_train"].map(iv_strength)
    ranking["iv_valid_mean"] = by_fold.mean(axis=1).round(4)
    ranking["iv_valid_min"] = by_fold.min(axis=1).round(4)
    ranking = ranking.sort_values("iv_train", ascending=False).rename_axis("feature").reset_index()

    TABLES.mkdir(parents=True, exist_ok=True)
    tables.to_csv(TABLES / "woe_tables.csv", index=False)
    ranking.to_csv(TABLES / "iv_ranking.csv", index=False)
    by_fold.rename_axis("feature").to_csv(TABLES / "iv_by_fold.csv")

    with pd.option_context("display.width", 160, "display.max_colwidth", 70):
        print(f"WoE bins fitted on training loans 2012-{TRAIN_LAST_YEAR} ({len(df):,}); 2015 locked.\n")
        print("Information value (train; validation = bins from each fold's past, IV on its next half-year):")
        print(ranking.to_string(index=False))
        for f in ranking["feature"]:
            print(f"\n{f}")
            print(tables.loc[tables["feature"] == f, cols[1:]].to_string(index=False))
    print("\nSaved reports/tables/woe_tables.csv, iv_ranking.csv and iv_by_fold.csv")


if __name__ == "__main__":
    main()
