"""Default rate against each model feature, with 95% confidence intervals, training years only.

Why: before modelling, see which features separate good and bad loans and how
certain each rate is. Small groups (for example the top credit-score band) can
show rates that are noise; a Wilson interval makes that visible. Analysis uses
2012-2014 only, so the 2015 test year stays untouched (D-002).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TRAIN_LAST_YEAR
from src.leakage import FEATURES

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
NUMERIC = ["fico_n", "revenue", "dti_n", "loan_amnt"]
Z95 = 1.959964

BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"


def wilson_interval(defaults, loans, z: float = Z95):
    """95% Wilson score interval for a proportion; stays inside 0-1 even for small groups."""
    defaults = np.asarray(defaults, dtype=float)
    loans = np.asarray(loans, dtype=float)
    p = defaults / loans
    denom = 1 + z**2 / loans
    centre = (p + z**2 / (2 * loans)) / denom
    half = z * np.sqrt(p * (1 - p) / loans + z**2 / (4 * loans**2)) / denom
    return centre - half, centre + half


def rate_table(feature: str, x: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Numeric features: training deciles in value order; categoricals: levels sorted by rate."""
    if feature in NUMERIC:
        bins = pd.qcut(x, 10, duplicates="drop")
        table = y.groupby(bins, observed=True).agg(loans="size", defaults="sum")
        lowest = x.min()
        table.index = [f"{max(iv.left, lowest):,.0f} to {iv.right:,.0f}" for iv in table.index]
    else:
        table = y.groupby(x.astype(str)).agg(loans="size", defaults="sum")
        table = table.iloc[np.argsort((table["defaults"] / table["loans"]).to_numpy(), kind="stable")]
    low, high = wilson_interval(table["defaults"], table["loans"])
    table["default_rate_pct"] = (100 * table["defaults"] / table["loans"]).round(2)
    table["ci_low_pct"] = (100 * low).round(2)
    table["ci_high_pct"] = (100 * high).round(2)
    table.index.name = "group"
    return table.reset_index().assign(feature=feature)


def univariate_gini(feature: str, x: pd.Series, y: pd.Series) -> float:
    """Gini = |2 * AUC - 1| of one feature on its own. Categoricals are scored by their
    level's training default rate, so their Gini is slightly optimistic."""
    if feature in NUMERIC:
        score = x
    else:
        score = x.astype(str).map(y.groupby(x.astype(str)).mean())
    known = score.notna()
    return abs(2 * roc_auc_score(y[known], score[known]) - 1)


def plot(tables: list, ranking: pd.DataFrame, average_pct: float, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex=True)
    by_feature = {t["feature"].iloc[0]: t for t in tables}
    for ax, (feature, gini) in zip(axes.flat, ranking[["feature", "gini"]].itertuples(index=False)):
        t = by_feature[feature]
        ypos = np.arange(len(t))
        ax.axvline(average_pct, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.errorbar(t["default_rate_pct"], ypos,
                    xerr=[t["default_rate_pct"] - t["ci_low_pct"], t["ci_high_pct"] - t["default_rate_pct"]],
                    fmt="o", color=BLUE, markersize=5, elinewidth=2, capsize=0, zorder=2)
        ax.set_yticks(ypos, t["group"], fontsize=8, color=TEXT)
        ax.set_title(f"{feature}  (Gini {gini:.2f})", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Default rate (%)", fontsize=8, color=MUTED)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, labelbottom=True)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
    upper = max(t["ci_high_pct"].max() for t in tables)
    axes.flat[0].set_xlim(0, 5 * np.ceil(upper / 5))  # shared scale: panels compare at a glance
    for ax in axes.flat[len(ranking):]:
        ax.axis("off")
    fig.suptitle(
        f"Default rate by feature, training loans 2012-{TRAIN_LAST_YEAR}, with 95% intervals "
        f"(dashed line: average {average_pct:.1f}%). Panels ordered by Gini.",
        fontsize=11, color=TEXT, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    train = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR]
    y = train["Default"].astype(int)
    average_pct = 100 * y.mean()
    print(f"Training loans {len(train):,}, default rate {average_pct:.2f}%\n")

    tables = [rate_table(f, train[f], y) for f in FEATURES]
    ranking = (
        pd.DataFrame({"feature": FEATURES, "gini": [univariate_gini(f, train[f], y) for f in FEATURES]})
        .sort_values("gini", ascending=False)
        .reset_index(drop=True)
    )
    ranking["gini"] = ranking["gini"].round(3)

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rates = pd.concat(tables, ignore_index=True)
    cols = ["feature", "group", "loans", "defaults", "default_rate_pct", "ci_low_pct", "ci_high_pct"]
    rates[cols].to_csv(TABLES / "eda_default_rates.csv", index=False)
    ranking.to_csv(TABLES / "eda_feature_ranking.csv", index=False)
    plot(tables, ranking, average_pct, FIGURES / "eda_default_rates.png")

    print("Single-feature ranking (Gini = |2 * AUC - 1|):")
    print(ranking.to_string(index=False))
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        for t in tables:
            print(f"\n{t['feature'].iloc[0]}")
            print(t[cols[1:]].to_string(index=False))
    print("\nSaved reports/tables/eda_default_rates.csv, reports/tables/eda_feature_ranking.csv "
          "and reports/figures/eda_default_rates.png")


if __name__ == "__main__":
    main()
