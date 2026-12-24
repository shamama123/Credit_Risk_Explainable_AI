"""Reason codes in English and German from the champion's TreeSHAP values (D-020).

Why: an applicant who is declined is owed the main reasons in plain language. Each
reason comes from a feature whose contribution raises the PD; up to four are given,
largest first, and a contribution below MIN_PUSH (log-odds) is too small to state.
Every text names the applicant's own value, so the reason can be checked.

Until the cut-off is set, "declined" means a calibrated PD above the break-even PD
of about 9% from the problem statement. Only aggregate results are saved; the
example printed at the end is an invented applicant, not a borrower record.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import Platt, split_newest
from src.config import TRAIN_LAST_YEAR
from src.explain import LABELS, scorecard_contributions, top_adverse, tree_shap
from src.features import scorecard_pipeline
from src.gbm import GBM_FEATURES, gbm_frame
from src.leakage import FEATURES
from src.scorecard import CORE, TRIAL
from src.tune import model as xgb_model

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
TABLES = ROOT / "reports" / "tables"

MAX_REASONS = 4
MIN_PUSH = 0.02
BREAK_EVEN_PD = 0.09

CODES = {"fico_n": "RC01", "loan_to_income": "RC02", "dti_n": "RC03",
         "purpose": "RC04", "home_ownership_n": "RC05", "emp_ni": "RC06"}

TEXTS = {
    "fico_n": ("Credit score of {v} is lower than for most approved applicants",
               "Der Kredit-Score von {v} liegt unter dem der meisten bewilligten Antragsteller"),
    "loan_to_income": ("Requested amount is high relative to income ({v} of annual income)",
                       "Der beantragte Betrag ist im Verhältnis zum Einkommen hoch ({v} des Jahreseinkommens)"),
    "dti_n": ("Existing debt payments are high relative to income (debt-to-income {v})",
              "Die bestehenden Schuldenzahlungen sind im Verhältnis zum Einkommen hoch (Schuldenquote {v})"),
    "purpose": ("Loan purpose ({v}) carries a higher repayment risk",
                "Der Verwendungszweck ({v}) ist mit einem höheren Ausfallrisiko verbunden"),
    "home_ownership_n": ("Housing situation ({v}) is associated with a higher repayment risk",
                         "Die Wohnsituation ({v}) ist mit einem höheren Ausfallrisiko verbunden"),
    "emp_ni": ("Length of employment was not provided",
               "Die Dauer der Beschäftigung wurde nicht angegeben"),
}

PURPOSE = {
    "debt_consolidation": ("debt consolidation", "Umschuldung"),
    "credit_card": ("credit card refinancing", "Ablösung von Kreditkartenschulden"),
    "home_improvement": ("home improvement", "Renovierung"),
    "major_purchase": ("major purchase", "größere Anschaffung"),
    "small_business": ("small business", "Kleinunternehmen"),
    "car": ("car", "Auto"),
    "medical": ("medical costs", "medizinische Kosten"),
    "moving": ("moving", "Umzug"),
    "vacation": ("vacation", "Urlaub"),
    "house": ("house purchase", "Hauskauf"),
    "wedding": ("wedding", "Hochzeit"),
    "renewable_energy": ("renewable energy", "erneuerbare Energie"),
    "educational": ("education", "Ausbildung"),
    "other": ("other", "sonstiger Zweck"),
}
HOME = {"RENT": ("renting", "Miete"), "MORTGAGE": ("owner with mortgage", "Eigentum mit Hypothek"),
        "OWN": ("owner", "Eigentum ohne Hypothek"), "OTHER": ("other", "sonstige")}


def format_value(feature: str, value, lang: int) -> str:
    """lang 0 = English, 1 = German (space before the percent sign)."""
    if feature == "fico_n":
        return f"{value:.0f}"
    if feature in ("loan_to_income", "dti_n"):
        pct = value * 100 if feature == "loan_to_income" else value
        text = f"{pct:.0f}%" if lang == 0 else f"{pct:.0f} %"
        return text
    if feature == "purpose":
        return PURPOSE.get(str(value), (str(value).replace("_", " "),) * 2)[lang]
    if feature == "home_ownership_n":
        return HOME.get(str(value), (str(value).lower(),) * 2)[lang]
    return ""


def reasons(contribs: pd.Series, values: pd.Series, max_reasons: int = MAX_REASONS,
            min_push: float = MIN_PUSH) -> list:
    """Features that raise the PD by at least min_push, largest first, with texts in both languages."""
    up = contribs[GBM_FEATURES]
    up = up[up >= min_push].sort_values(ascending=False).head(max_reasons)
    out = []
    for feature, push in up.items():
        en, de = TEXTS[feature]
        out.append({"code": CODES[feature], "feature": feature, "push": float(push),
                    "en": en.format(v=format_value(feature, values[feature], 0)),
                    "de": de.format(v=format_value(feature, values[feature], 1))})
    return out


def fit_champion(df: pd.DataFrame, y: pd.Series, train_idx: np.ndarray):
    """The champion exactly as fixed in D-018 and D-019."""
    fit_idx, cal_idx = split_newest(train_idx, df["issue_d"].to_numpy())
    X = gbm_frame(df)
    booster = xgb_model({}, monotone=True).fit(X.iloc[fit_idx], y.iloc[fit_idx])
    platt = Platt().fit(booster.predict_proba(X.iloc[cal_idx])[:, 1], y.iloc[cal_idx])
    return X, booster, platt, fit_idx


def example_applicant(like: pd.DataFrame = None) -> pd.DataFrame:
    """An invented applicant, used only to show the output format; categories follow the model frame."""
    def cat(column, value):
        if like is None:
            return pd.Categorical([value])
        levels = like[column].cat.categories
        return pd.Categorical([value if value in levels else "other"], categories=levels)
    return pd.DataFrame({"fico_n": [667.0], "dti_n": [31.5], "loan_to_income": [0.42],
                         "purpose": cat("purpose", "small_business"),
                         "home_ownership_n": cat("home_ownership_n", "RENT"), "emp_ni": [1]})


def reason_summary(contribs: pd.DataFrame, max_reasons: int = MAX_REASONS, min_push: float = MIN_PUSH):
    """Vectorised: number of reasons per applicant, first reason, and whether each feature is among the reasons."""
    c = contribs[GBM_FEATURES].to_numpy()
    eligible = c >= min_push
    rank = (-np.where(eligible, c, -np.inf)).argsort(axis=1).argsort(axis=1)
    given = eligible & (rank < max_reasons)
    first = np.where(eligible.any(axis=1), np.array(GBM_FEATURES)[c.argmax(axis=1)], "none")
    return given.sum(axis=1), pd.Series(first), pd.DataFrame(given, columns=GBM_FEATURES)


def main() -> None:
    df = pd.read_parquet(CLEAN)
    df = df[df["issue_d"].dt.year <= TRAIN_LAST_YEAR + 1].reset_index(drop=True)
    y = df["Default"].astype(int)
    years = df["issue_d"].dt.year.to_numpy()
    train_idx, test_idx = np.flatnonzero(years <= TRAIN_LAST_YEAR), np.flatnonzero(years == TRAIN_LAST_YEAR + 1)

    X, booster, platt, fit_idx = fit_champion(df, y, train_idx)
    slope = float(platt.lr_.coef_[0, 0])
    X_test = X.iloc[test_idx]
    pd_test = platt.predict(booster.predict_proba(X_test)[:, 1])
    shap = tree_shap(booster, X_test, scale=slope)
    declined = pd_test > BREAK_EVEN_PD

    counts, first_reason, given = reason_summary(shap[declined])
    n_reasons = pd.Series(counts).value_counts(normalize=True).sort_index()
    first = first_reason.value_counts(normalize=True).reindex(GBM_FEATURES, fill_value=0.0)
    no_reason = float((first_reason == "none").mean())
    anywhere = given.mean()
    frequency = pd.DataFrame({"code": pd.Series(CODES), "reason": pd.Series(LABELS),
                              "first_reason_share": first, "any_reason_share": anywhere})
    frequency = frequency.sort_values("first_reason_share", ascending=False)

    pipe = scorecard_pipeline(CORE + TRIAL).fit(df.loc[fit_idx, FEATURES], y.iloc[fit_idx])
    sc = scorecard_contributions(pipe, df.loc[fit_idx, FEATURES], df.loc[test_idx, FEATURES])
    xgb_top = top_adverse(shap, GBM_FEATURES)[declined].map(LABELS)
    sc_top = top_adverse(sc, GBM_FEATURES)[declined].map(LABELS)
    disagree = pd.crosstab(xgb_top[xgb_top != sc_top], sc_top[xgb_top != sc_top],
                           rownames=["XGBoost top"], colnames=["scorecard top"])

    texts = pd.DataFrame([{"code": CODES[f], "feature": LABELS[f], "english": TEXTS[f][0], "german": TEXTS[f][1]}
                          for f in CODES])
    TABLES.mkdir(parents=True, exist_ok=True)
    texts.to_csv(TABLES / "reason_code_texts.csv", index=False)
    frequency.round(4).to_csv(TABLES / "reason_code_frequency.csv", index_label="feature")
    disagree.to_csv(TABLES / "reason_code_disagreement.csv")

    pd.set_option("display.width", 200)
    print(f"Reason codes for 2015 applicants with a calibrated PD above {BREAK_EVEN_PD:.0%} "
          f"(provisional cut-off): {declined.sum():,} of {len(declined):,} ({declined.mean():.1%}).\n")
    print("Number of reasons given (share of declined applicants):")
    print(n_reasons.round(3).to_string())
    print(f"\nNo reason above the threshold: {no_reason:.1%} of declined applicants.")
    print("How often each reason is given:")
    print(frequency.round(3).to_string(index=False))
    print(f"\nTop reason differs from the scorecard for {(xgb_top != sc_top).mean():.1%} of declined applicants:")
    print(disagree.to_string())

    ex = example_applicant(like=X)
    ex_shap = tree_shap(booster, ex, scale=slope)
    ex_pd = platt.predict(booster.predict_proba(ex)[:, 1])[0]
    print(f"\nExample (invented applicant), calibrated PD {ex_pd:.1%}:")
    for r in reasons(ex_shap.iloc[0], ex.iloc[0]):
        print(f"  {r['code']}  EN: {r['en']}\n        DE: {r['de']}")
    print("\nSaved reports/tables/reason_code_texts.csv, reason_code_frequency.csv and reason_code_disagreement.csv")


if __name__ == "__main__":
    main()
