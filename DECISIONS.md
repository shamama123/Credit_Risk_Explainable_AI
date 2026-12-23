# Decisions

Each decision records what was decided, why, and what follows from it.

## D-001 Data source: Lending Club granting-model dataset (Zenodo)
- **Decision:** use the Lending Club dataset for granting models (Zenodo, DOI 10.5281/zenodo.11295916, CC BY 4.0).
- **Reason:** clear open licence, 1.35M loans, application-time fields only, and issue dates that allow an out-of-time test.
- **Consequence:** the data is never committed; `src/download.py` fetches it and checks its MD5. US data, so limitations are stated for a German use case.

## D-002 Population: loans issued 2012 to 2015
- **Decision:** model only loans issued 2012 to 2015; train on 2012 to 2014, test out of time on 2015.
- **Reason:** loans still running were removed by the dataset authors, so later years keep mainly fast defaults or early payoffs. Default rates by issue year show this: 15.6% to 20.2% for 2012 to 2015, 23% for 2016 and 2017, and 15.8% for 2018.
- **Consequence:** 786,816 loans in scope (411,273 train, 375,543 out-of-time test). Open: whether some 2015 loans with 60-month terms were still running and dropped.

## D-003 Raw data is read-only
- **Decision:** files in `data/raw/` are never edited.
- **Reason:** cleaning choices must be visible, reviewable and reversible.
- **Consequence:** all cleaning is code that reads `data/raw/` and writes `data/processed/`.

## D-004 Typed Parquet as the working copy
- **Decision:** load the raw CSV once with an explicit type for every column, parse `issue_d` as a date, and save `data/processed/loans_typed.parquet`. Values are not changed at this step.
- **Reason:** CSV loses types and is slow to read; explicit types fail loudly on unexpected columns or dates instead of guessing.
- **Consequence:** later steps read the 34 MB Parquet file; a reconciliation (rows, defaults, total loan amount) must match the CSV exactly.

## D-005 Target definition and CRR Art. 178
- **Decision:** use the dataset's `Default` column (1 = charged off, 0 = fully paid) as the target.
- **Reason:** it is the only outcome available; there is no payment history to rebuild a 90-days-past-due flag.
- **Consequence:** CRR Art. 178 defines default at 90 days past due; Lending Club charges off later, typically after 120 days or more. Some loans that recovered after 90 days past due count as good here but would be defaults for a bank, so PDs from this model are likely lower than regulatory PDs. Stated as a limitation in the model card.

## D-006 Expect drift between train and out-of-time test
- **Decision:** treat the level shift between training years and 2015 as a finding, not a problem to tune away.
- **Reason:** the default rate by issue quarter rises smoothly from 2012 to 2015: 17.2% on average for 2012 to 2014 (train) against 20.2% for 2015 (test).
- **Consequence:** a model fitted on 2012 to 2014 is expected to under-predict 2015 PDs. Calibration and population stability (PSI) are checked on the out-of-time year and reported as they are; the test year is never used for fitting.

## D-007 Feature set

**Decision:** the model may use 8 application-time columns: revenue, dti_n, loan_amnt, fico_n, experience_c, emp_length, purpose, home_ownership_n.
**Reason:** each is known when the application arrives and has the same meaning in every year.
**Consequence:** `check_features()` stops any training run that receives another column. Changing the list means changing this decision and the tests.

## D-008 Excluded columns and geography

**Decision:** exclude desc, title, id and issue_d as features, and never allow int_rate, grade or sub_grade. Keep addr_state and zip_code out of the model, but use them for fairness diagnostics.
**Reason:** desc measures the issue year (59% filled in 2012, 0% in 2015); title repeats purpose as free text; the lender's grade and rate copy its old model; geography is a proxy for protected groups and means nothing for a German applicant.
**Consequence:** the model gives up some apparent accuracy in exchange for one that holds in a later year and can be defended to a regulator. Full table: docs/leakage_audit.md.

## D-009 Cleaning rules learned on training years only

**Decision:** `Cleaner.fit()` learns its rules from 2012-2014 loans and `transform()` applies them to every year. dti is clipped to the training range (0 to 39.99); income is capped at the training 99.9th percentile (500,000); emp_length "NI" stays its own level; category levels with fewer than 1,000 training loans or unseen in training go to a fallback (purpose to "other", home ownership to RENT). Loan amount and FICO are unchanged.
**Reason:** training data has no missing values, but 2015 has values training never saw: 70 loans with dti above 40 (Lending Club appears to have relaxed its limit) and a new purpose, "educational". "NI" defaults at 22.1% versus about 17%, so its missingness carries information. Choosing rules on 2015 would make the test dishonest.
**Consequence:** no loans are dropped (786,816 rows, 146,631 defaults before and after). Learned rules are saved to reports/tables/cleaning_rules.json.

## D-010 Drop experience_c

**Decision:** remove experience_c from the features; the model uses 7 columns. Updates D-007.
**Reason:** it equals 1 for all 411,273 training loans, so it carries no information.
**Consequence:** listed as excluded in src/leakage.py, where a test rejects it.

## D-011 Validation design and baselines

**Decision:** models are compared on four expanding-window time folds inside 2012-2014. Each fold trains on every loan issued before a cut-off and validates on the next half-year (2013 H1, 2013 H2, 2014 H1, 2014 H2). The metric set is ROC-AUC and Gini, PR-AUC and KS for ranking, and the Brier score for probability quality. Every model must beat two baselines: the training default rate for everyone, and a logistic regression on FICO alone. 2015 stays locked until the final out-of-time test.
**Reason:** a lender scores applications that arrive after the model was built, so a random split would let later loans inform the model and overstate performance. Half-year steps give four folds of at least 53,000 validation loans; yearly steps give only two, and quarterly steps make the early folds small. On these folds FICO alone reaches Gini 0.16 (KS 0.12, Brier 0.139 against 0.141 for the constant), and its Gini varies by only 0.01 across folds while the validation default rate rises from 15.7% to 19.1%.
**Consequence:** `src/validation.py` defines the folds and metrics and raises an error if a loan issued after 2014 reaches them. Results are in reports/tables/baseline_cv.csv and baseline_summary.csv. Brier and PR-AUC depend on the default rate, so models are compared within a fold, not across folds.

## D-012 WoE binning rules and feature shortlist

**Decision:** features are binned on training loans only, starting from 20 quantile bins, with at least 5% of loans per bin. Numeric bins are merged until the default rate moves in one direction. Categories are sorted by default rate and small levels pooled, except employment length, which is binned as not informed (NI) versus informed. FICO, dti, income and loan amount (IV 0.03 to 0.10) form the core of the scorecard. Purpose, home ownership and employment NI (IV 0.005 to 0.018) stay on trial: the Day 9 scorecard keeps each only if it raises the cross-validated Gini and its coefficient has the expected sign.
**Reason:** monotonic bins make every score point explainable, and 5% bins keep each rate stable. Fitted on each fold's past, the bins give almost the same IV on the next half-year (FICO 0.098 against 0.104 on training), so they are not overfitted. Pooling the small purposes costs little IV (0.018 against 0.020 with all 12 levels). Employment length has no trend by years: sorting its levels by rate produced groups such as "8 years / < 1 year" that cannot be explained, while NI versus informed keeps the same IV (0.0054) in 2 bins. The three weak features are below the usual 0.02 rule of thumb but stable out of time, so a test on the folds decides, not the rule alone.
**Consequence:** `src/woe.py` (WoEBinner, fit/transform) is refitted inside every fold from Day 9 on. WoE tables and IV are in reports/tables/woe_tables.csv, iv_ranking.csv and iv_by_fold.csv.

## D-013 Logistic scorecard as the benchmark model

**Decision:** the benchmark model is an unpenalised logistic regression on the WoE values of all 7 features, with bins and model refitted inside every time fold. Scores are scaled so that 600 points means odds of 50 goods to 1 bad and every 20 points doubles the odds; each bin carries fixed points, and an unseen or missing value scores as average risk (WoE 0). Every model run is logged in a local MLflow store (mlflow.db, git-ignored) with telemetry switched off.
**Reason:** the scorecard is the standard a bank compares any new model against, and its points can be explained line by line. Cross-validated Gini is 0.281 (KS 0.202, Brier 0.136) against 0.162 for FICO alone. Under the D-012 trial, purpose (+0.006), home ownership (+0.004) and employment NI (+0.002) each raised Gini in all 4 folds with the expected sign, so all three are kept. Loan amount earns almost as many points as FICO (31 against 34) once income is in the model, which suggests a loan-to-income ratio for feature building.
**Consequence:** every later model must beat Gini 0.281 on the same folds to justify its complexity. Points table: reports/tables/scorecard_points.csv; fold results: scorecard_cv.csv and scorecard_trial.csv.

## D-014 Loan-to-income replaces loan amount and income

**Decision:** the scorecard uses loan-to-income (loan amount divided by annual income, computed from each application's own values) in place of both loan amount and income, leaving 6 features: FICO, DTI, loan-to-income, purpose, home ownership and employment NI. All transforms run in one sklearn pipeline (ratio features, WoE binning, logistic regression) that is fitted inside every time fold. Monthly debt payment (DTI times monthly income) is rejected.
**Reason:** loan-to-income has the highest information value of any feature (0.124 against 0.104 for FICO), with default rising steadily from 10% to 27% across its bins. Replacing loan amount with it raised cross-validated Gini from 0.281 to 0.286 in all 4 folds. With it in the model, income's coefficient falls to about zero with the wrong sign, and dropping income changes Gini by less than 0.001 in every fold, so its information is already inside the ratio. Adding monthly debt gained 0.0004 with a wrong sign. One variable per idea keeps reason codes clear. The ratio learns nothing from data, so it cannot carry information across time periods. Instalment, credit history length and revolving utilisation are not in the dataset, so those ratios could not be built.
**Consequence:** the benchmark to beat is now Gini 0.286 (KS 0.208, Brier 0.136) with 6 features. Ratios live in src/ratios.py and every later model reuses them. Results: reports/tables/features_cv.csv, features_trial.csv, ratio_woe_tables.csv and the updated scorecard tables.
