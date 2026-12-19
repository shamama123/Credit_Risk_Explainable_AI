# Leakage audit

Each column was checked for one question: would its value be known, and mean the same thing, at the moment a German lender decides on an application? The roles are enforced in code by `src/credit_risk/leakage.py` and tested in `tests/test_leakage.py`. Evidence comes from `python -m src.credit_risk.leakage_checks`.

| Column | Role | Evidence and reason |
|---|---|---|
| revenue | feature | stated annual income, known at application |
| dti_n | feature | debt-to-income ratio, known at application; value 999 handled in cleaning |
| loan_amnt | feature | amount requested |
| fico_n | feature | credit bureau score at application; stands in for a SCHUFA score |
| experience_c | excluded | equal to 1 for all 411,273 training loans (D-010) |
| emp_length | feature | years employed, stated by the applicant |
| purpose | feature | stated loan purpose |
| home_ownership_n | feature | housing status, stated by the applicant |
| id | excluded | row key, no information about the borrower |
| issue_d | excluded | used for the time split only; as a feature it leaks the vintage |
| Default | target | the outcome to predict |
| desc | excluded | filled 59.3% in 2012, 35.7% in 2013, 6.6% in 2014, 0.0% in 2015: measures the year, not the borrower; free text may hold personal details |
| title | excluded | 100% filled but 44,492 distinct values; the common ones repeat purpose |
| addr_state | fairness only | 51 states, default rate 12.8% to 25.3% across the 47 with 100+ loans; no meaning for a German applicant |
| zip_code | fairness only | 929 areas, 11.3% to 27.0% across the 411 with 100+ loans; 176 areas below 100 loans; proxy for protected groups |

Never allowed, even if a future data version adds them: `int_rate`, `grade`, `sub_grade`. They are outputs of the lender's own scoring, so a model trained on them would copy the old model instead of measuring risk.
