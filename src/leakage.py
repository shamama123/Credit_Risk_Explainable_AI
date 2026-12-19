"""Column roles from the leakage audit and a guard for the feature set.

Every column in the data has exactly one role. Only FEATURE columns may
reach a model; check_features() raises if anything else does.
"""

FEATURES = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "emp_length",
    "purpose",
    "home_ownership_n",
]

EXCLUDED = {
    "id": "row key, carries no information about the borrower",
    "issue_d": "used for the time split only; as a feature it would leak the vintage",
    "Default": "the target",
    "experience_c": "equal to 1 for all 411,273 training loans, so it carries no information (D-010)",
    "desc": "filled 59% in 2012 and 0% in 2015: measures the issue year, not the borrower; free text may hold personal details",
    "title": "free text that repeats purpose (44,492 variants); may hold personal details",
    "zip_code": "geographic proxy for protected groups; 176 areas with fewer than 100 loans; used only for fairness diagnostics",
    "addr_state": "geographic proxy with no meaning for a German applicant; used only for fairness diagnostics",
}

BANNED_ALWAYS = {"int_rate", "grade", "sub_grade"}


def check_features(columns) -> None:
    """Raise ValueError if any column outside FEATURES is in the feature set."""
    columns = list(columns)
    banned = [c for c in columns if c in EXCLUDED or c in BANNED_ALWAYS]
    unknown = [c for c in columns if c not in FEATURES and c not in banned]
    if banned or unknown:
        raise ValueError(f"Not allowed as features: banned={banned}, unknown={unknown}")
