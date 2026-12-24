"""Fairness checks by geography, and stability of scores and features (PSI).

Why: the data hold no protected attributes (age, sex, origin), so direct fairness
tests are not possible. Geography is kept out of the model (D-007) but can stand in
for protected groups, so the champion (D-019) is checked across the four US census
regions and the larger states: does it rank as well, is its PD level right, and do
approval rates differ more than the four-fifths rule allows? Approval is shown at
the break-even cut-off (D-022) and at an illustrative 50% approval rate.

The population stability index (PSI) compares 2015 with the reference period, for
the score (by rating grade) and for each numeric feature (by training deciles). It
also tests one hypothesis for the higher Gini on 2015 (D-019): a wider spread of
applicants. Only aggregates are saved.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.calibrate import split_newest
from src.config import TRAIN_LAST_YEAR
from src.rating import BOUNDS, break_even_pd, grade
from src.reason_codes import fit_champion

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

MIN_STATE_LOANS = 5_000
FOUR_FIFTHS = 0.8
REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_TO_REGION = {s: r for r, states in REGIONS.items() for s in states.split()}


def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray) -> float:
    """Population stability index over fixed bins; empty bins get a small floor."""
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def decile_edges(values: np.ndarray) -> np.ndarray:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def group_table(groups: pd.Series, pd_values: np.ndarray, y: np.ndarray, cutoffs: dict) -> pd.DataFrame:
    rows = []
    for g, idx in groups.groupby(groups, observed=True).groups.items():
        pos = groups.index.get_indexer(idx)
        yy, pp = y[pos], pd_values[pos]
        row = {"group": g, "loans": len(pos), "default_rate": yy.mean(), "mean_pd": pp.mean(),
               "pd_minus_default_rate": pp.mean() - yy.mean(),
               "gini": 2 * roc_auc_score(yy, pp) - 1 if 0 < yy.sum() < len(yy) else np.nan}
        for name, cut in cutoffs.items():
            row[f"approval_{name}"] = (pp < cut).mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("group")
    for name in cutoffs:
        table[f"impact_ratio_{name}"] = table[f"approval_{name}"] / table[f"approval_{name}"].max()
    return table


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR + 1].reset_index(drop=True)
    y = df["Default"].astype(int)
    years = df["issue_d"].dt.year.to_numpy()
    train_idx, test_idx = np.flatnonzero(years <= TRAIN_LAST_YEAR), np.flatnonzero(years == TRAIN_LAST_YEAR + 1)

    X, booster, platt, fit_idx = fit_champion(df, y, train_idx)
    _, cal_idx = split_newest(train_idx, df["issue_d"].to_numpy())
    pd_test = platt.predict(booster.predict_proba(X.iloc[test_idx])[:, 1])
    pd_ref = platt.predict(booster.predict_proba(X.iloc[cal_idx])[:, 1])
    y_test = y.iloc[test_idx].to_numpy()

    cutoffs = {"break_even": break_even_pd(), "half": float(np.median(pd_test))}
    states = df["addr_state"].iloc[test_idx].astype(str).reset_index(drop=True)
    regions = states.map(STATE_TO_REGION).fillna("Unmapped")
    by_region = group_table(regions, pd_test, y_test, cutoffs)
    big = states.value_counts()
    big_states = states.where(states.isin(big[big >= MIN_STATE_LOANS].index))
    by_state = group_table(big_states.dropna(), pd_test, y_test, cutoffs).sort_values("pd_minus_default_rate")

    score_psi = psi(pd_ref, pd_test, np.array(BOUNDS))
    grade_shares = pd.DataFrame({"reference": pd.Series(grade(pd_ref)).value_counts(normalize=True, sort=False),
                                 "2015": pd.Series(grade(pd_test)).value_counts(normalize=True, sort=False)})
    ref_rows, cur_rows = X.iloc[train_idx], X.iloc[test_idx]
    feature_psi = pd.Series({f: psi(ref_rows[f].to_numpy(float), cur_rows[f].to_numpy(float),
                                    decile_edges(ref_rows[f].to_numpy(float)))
                             for f in ["fico_n", "dti_n", "loan_to_income"]})
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    spread = pd.Series({"reference": logit(pd_ref).std(), "2015": logit(pd_test).std()})

    TABLES.mkdir(parents=True, exist_ok=True)
    by_region.round(4).to_csv(TABLES / "fairness_by_region.csv")
    by_state.round(4).to_csv(TABLES / "fairness_by_state.csv")
    pd.DataFrame({"psi": feature_psi}).rename_axis("feature").assign(score_psi=score_psi).round(4).to_csv(
        TABLES / "stability_psi.csv")

    pd.set_option("display.width", 220)
    show = ["loans", "default_rate", "mean_pd", "pd_minus_default_rate", "gini", "approval_break_even",
            "impact_ratio_break_even", "approval_half", "impact_ratio_half"]
    print(f"Fairness by census region, 2015 ({len(y_test):,} loans). Cut-offs: break-even PD "
          f"{cutoffs['break_even']:.3f}, 50% approval PD {cutoffs['half']:.3f}. Four-fifths rule: ratio >= {FOUR_FIFTHS}.\n")
    print(by_region[show].round(4).to_string())
    print(f"\nStates with at least {MIN_STATE_LOANS:,} loans: {len(by_state)}. Largest calibration gaps (PD minus default rate):")
    extremes = pd.concat([by_state.head(3), by_state.tail(3)])
    print(extremes[~extremes.index.duplicated()][show].round(4).to_string())
    below = by_state[by_state["impact_ratio_half"] < FOUR_FIFTHS].index.tolist()
    print(f"States below the four-fifths ratio at 50% approval: {below if below else 'none'}")
    print(f"Gini range across these states: {by_state['gini'].min():.3f} to {by_state['gini'].max():.3f}")
    print(f"\nStability: score PSI (by grade) reference {TRAIN_LAST_YEAR} late window vs 2015 = {score_psi:.4f}")
    print(grade_shares.round(4).to_string())
    print("\nFeature PSI, 2012-2014 vs 2015 (below 0.1 stable, 0.1-0.25 watch, above 0.25 shift):")
    print(feature_psi.round(4).to_string())
    print(f"\nSpread of the score (std of log-odds): reference {spread['reference']:.3f}, 2015 {spread['2015']:.3f}")
    print("\nSaved reports/tables/fairness_by_region.csv, fairness_by_state.csv and stability_psi.csv")


if __name__ == "__main__":
    main()
