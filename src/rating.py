"""Rating scale (master scale) and the approval cut-off for the champion (D-019).

Why: a bank runs credit decisions on rating grades with fixed PD bands, checks each
grade with a binomial test, and sets the cut-off from the cost of each error. The
grade bands below were fixed before the 2015 results were read. Costs follow the
problem statement: a defaulted loan loses LGD x amount; a good loan earns a net
margin on half the amount over three years. With a 3% margin and 45% LGD the
break-even PD is 1.5 x 3% / (1.5 x 3% + 45%), about 9.1%.

Reported on 2015: grade table with binomial tests, the break-even cut-off and its
approval rate, a sensitivity grid over margin and LGD, the margin needed for a given
approval rate, and the champion against the scorecard at equal approval rates.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.calibrate import Platt, split_newest
from src.config import TRAIN_LAST_YEAR
from src.features import scorecard_pipeline
from src.leakage import FEATURES
from src.reason_codes import fit_champion
from src.scorecard import CORE, TRIAL

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

GRADES = ["A", "B", "C", "D", "E", "F", "G"]
BOUNDS = [0.0, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 1.0]  # PD bands, fixed before reading 2015
MARGIN, LGD, YEARS_ON_HALF_BALANCE = 0.03, 0.45, 1.5      # problem statement assumptions
ALPHA = 0.01


def break_even_pd(margin: float = MARGIN, lgd: float = LGD) -> float:
    gain = YEARS_ON_HALF_BALANCE * margin
    return gain / (gain + lgd)


def margin_for_cutoff(pd_cut: float, lgd: float = LGD) -> float:
    """Net yearly margin at which pd_cut is the break-even PD."""
    return pd_cut * lgd / ((1 - pd_cut) * YEARS_ON_HALF_BALANCE)


def profit(approve: np.ndarray, y: np.ndarray, amount: np.ndarray, margin: float = MARGIN, lgd: float = LGD) -> float:
    """Realised profit of the approved loans: margin on goods minus loss on defaults."""
    gain = YEARS_ON_HALF_BALANCE * margin * amount
    return float(np.where(approve, np.where(y == 1, -lgd * amount, gain), 0.0).sum())


def grade(pd_values: np.ndarray) -> pd.Categorical:
    return pd.cut(pd_values, BOUNDS, labels=GRADES, right=False)


def grade_table(pd_values: np.ndarray, y: np.ndarray, amount: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"grade": grade(pd_values), "pd": pd_values, "y": y, "amount": amount})
    rows = []
    for g, part in frame.groupby("grade", observed=False):
        n, k = len(part), int(part["y"].sum())
        mean_pd = float(part["pd"].mean()) if n else np.nan
        p = binomtest(k, n, mean_pd, alternative="greater").pvalue if n else np.nan
        rows.append({"grade": g, "pd_band": f"{BOUNDS[GRADES.index(g)]:.0%}-{BOUNDS[GRADES.index(g) + 1]:.0%}",
                     "loans": n, "share": n / len(frame), "mean_pd": mean_pd, "default_rate": k / n if n else np.nan,
                     "binomial_p": p, "too_many_defaults": bool(p < ALPHA) if n else None,
                     "expected_loss_rate": LGD * mean_pd})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR + 1].reset_index(drop=True)
    y = df["Default"].astype(int)
    years = df["issue_d"].dt.year.to_numpy()
    train_idx, test_idx = np.flatnonzero(years <= TRAIN_LAST_YEAR), np.flatnonzero(years == TRAIN_LAST_YEAR + 1)

    X, booster, platt, fit_idx = fit_champion(df, y, train_idx)
    pd_xgb = platt.predict(booster.predict_proba(X.iloc[test_idx])[:, 1])
    _, cal_idx = split_newest(train_idx, df["issue_d"].to_numpy())
    pipe = scorecard_pipeline(CORE + TRIAL).fit(df.loc[fit_idx, FEATURES], y.iloc[fit_idx])
    sc_platt = Platt().fit(pipe.predict_proba(df.loc[cal_idx, FEATURES])[:, 1], y.iloc[cal_idx])
    pd_sc = sc_platt.predict(pipe.predict_proba(df.loc[test_idx, FEATURES])[:, 1])

    y_test = y.iloc[test_idx].to_numpy()
    amount = df["loan_amnt"].iloc[test_idx].to_numpy(dtype=float)
    n = len(y_test)

    grades = grade_table(pd_xgb, y_test, amount)
    monotone = bool(grades["default_rate"].dropna().is_monotonic_increasing)

    cut = break_even_pd()
    approve = pd_xgb < cut
    approve_all = profit(np.ones(n, bool), y_test, amount)
    cutoff = pd.DataFrame([{
        "cutoff_pd": cut, "approval_rate": approve.mean(),
        "default_rate_approved": y_test[approve].mean() if approve.any() else np.nan,
        "default_rate_declined": y_test[~approve].mean(), "profit_per_applicant": profit(approve, y_test, amount) / n,
        "profit_per_applicant_approve_all": approve_all / n}])

    sens = []
    for m in (0.03, 0.05, 0.07, 0.09):
        for lgd in (0.35, 0.45, 0.60):
            c = break_even_pd(m, lgd)
            a = pd_xgb < c
            sens.append({"margin": m, "lgd": lgd, "break_even_pd": c, "approval_rate": a.mean(),
                         "profit_per_applicant": profit(a, y_test, amount, m, lgd) / n,
                         "approve_all_profit_per_applicant": profit(np.ones(n, bool), y_test, amount, m, lgd) / n})
    sens = pd.DataFrame(sens)

    rates = []
    for share in (0.3, 0.5, 0.7, 0.9):
        pd_cut = float(np.quantile(pd_xgb, share))
        a_x, a_s = pd_xgb <= pd_cut, pd_sc <= np.quantile(pd_sc, share)
        rates.append({"approval_rate": share, "pd_cutoff": pd_cut, "margin_needed": margin_for_cutoff(pd_cut),
                      "default_rate_approved_xgboost": y_test[a_x].mean(),
                      "default_rate_approved_scorecard": y_test[a_s].mean(),
                      "defaults_avoided_per_10000_applicants": (y_test[a_s].sum() - y_test[a_x].sum()) / n * 10_000})
    rates = pd.DataFrame(rates)

    TABLES.mkdir(parents=True, exist_ok=True)
    grades.round(4).to_csv(TABLES / "master_scale_2015.csv", index=False)
    cutoff.round(4).to_csv(TABLES / "cutoff_2015.csv", index=False)
    sens.round(4).to_csv(TABLES / "cutoff_sensitivity.csv", index=False)
    rates.round(4).to_csv(TABLES / "approval_rate_comparison.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Master scale on 2015 ({n:,} loans), champion PD after Platt scaling. "
          f"Binomial test one-sided (too many defaults), alpha {ALPHA}.\n")
    print(grades.round(4).to_string(index=False))
    print(f"\nDefault rate rises with every grade: {monotone}")
    print(f"\nCut-off at the break-even PD (margin {MARGIN:.0%}, LGD {LGD:.0%}):")
    print(cutoff.round(4).to_string(index=False))
    print("\nSensitivity of the cut-off to margin and LGD:")
    print(sens.round(4).to_string(index=False))
    print("\nAt fixed approval rates: margin needed to break even, and champion vs scorecard:")
    print(rates.round(4).to_string(index=False))
    print("\nSaved reports/tables/master_scale_2015.csv, cutoff_2015.csv, cutoff_sensitivity.csv "
          "and approval_rate_comparison.csv")


if __name__ == "__main__":
    main()
