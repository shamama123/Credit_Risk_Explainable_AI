# Data dictionary

Source: Lending Club loan dataset for granting models (Zenodo, DOI 10.5281/zenodo.11295916, CC BY 4.0).
1,347,681 loans issued 2007 to 2018, 15 columns. Definitions follow the dataset description; ranges come from `src/credit_risk/profile_raw.py`. Amounts are in US dollars.

The dataset authors kept only loans that ended as fully paid or defaulted, and removed interest rate, grade and sub-grade because Lending Club produced them with its own credit assessment.

| Column | Meaning | Type | Values seen | Known at application? | Notes and open questions |
|---|---|---|---|---|---|
| id | Loan identifier | int64 | unique for every row | n/a | Key only, never a feature |
| issue_d | Month and year the loan was issued | date | Jun 2007 to Dec 2018 | yes | Defines vintages and the time split (D-002) |
| revenue | Self-declared annual income at application | float | 1,896 to 10,999,200; median 65,000 | yes | Self-declared, not verified; extreme tail to investigate |
| dti_n | Monthly debt payments (excluding mortgage) divided by monthly income, in % | float | 0 to 999; median 17.6; 99th percentile 38.5 | yes | 999 looks like a placeholder code |
| loan_amnt | Amount requested | float | 500 to 40,000; median 12,000 | yes | Exposure for expected loss |
| fico_n | FICO score, average of the reported low and high range | float | 612 to 847.5; median 692 | yes | Values end in .5 because it is a range midpoint |
| experience_c | Credit-experience flag built by the dataset authors from the date of the borrower's previous credit compared with this loan; 1 = not new | int8 | almost all 1 (mean 1.00) | yes | Exact definition to confirm; nearly constant, so check the share of 0 |
| emp_length | Years in current job | category | "< 1 year" to "10+ years", plus "NI" | yes | "NI" = no information (78,188 loans, 5.8%): missing values stored as text |
| purpose | Purpose of the loan chosen by the borrower | category | 14 values; debt_consolidation 58% | yes | Small groups (educational: 423) may need merging |
| home_ownership_n | Housing status | category | MORTGAGE, RENT, OWN, OTHER | yes | OTHER (517) merges the original "any" and "none" |
| addr_state | US state of residence | category | 51 values | yes | Fairness group; possible proxy |
| zip_code | First three digits of the residence ZIP code | category | 945 values | yes | Fine-grained geography: possible proxy for protected groups |
| Default | Target: 1 = charged off, 0 = fully paid | int8 | 19.98% are 1 | no (outcome) | Charge-off is later than the CRR 90-days-past-due definition |
| title | Loan title written by the borrower | string | 61,451 values; 1.24% missing | yes | Free text; overlaps with purpose |
| desc | Loan description written by the borrower | string | 91.16% missing | yes | Free text that may contain personal details; which years have it is still to check |
