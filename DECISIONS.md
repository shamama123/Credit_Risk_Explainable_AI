# Decisions Log

Every analytical decision, with its evidence and its consequences. Each entry is dated so it can be read against the data and the situation at the time. Open items are marked **Open**.

## Dataset

- **Source:** Lending Club granting-model dataset, Zenodo, DOI [10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916), licence CC BY 4.0.
- **File:** `LC_loans_granting_model_dataset.csv`, about 1.35M loans with 15 columns, application-time fields only.
- **Handling:** fetched by `src/download.py` with an MD5 check. Never committed.

---

## D-001: Data source (2026-12-19)

**Decision.** Use the Lending Club granting-model dataset from Zenodo.

**Evidence**

- Open licence (CC BY 4.0), no login and no restriction on publishing results.
- About 1.35M loans, application-time fields only, with issue dates that allow an out-of-time test.

**Consequences**

- The data is never committed. `src/download.py` fetches it and checks its MD5.
- The loans are US consumer loans. The resulting limitations are stated in the model card.

**Status:** Accepted.

## D-002: Population is loans issued 2012 to 2015 (2026-12-19)

**Decision.** Model loans issued 2012 to 2015. Train on 2012-2014 and test out of time on 2015.

**Evidence**

- The dataset authors removed loans that were still running, so later years keep mainly fast defaults or early payoffs.
- The default rate by issue year shows this: 15.6% to 20.2% for 2012-2015, 23% for 2016 and 2017, and 15.8% for 2018.

**Consequences**

- 786,816 loans in scope: 411,273 for training and 375,543 for the out-of-time test.
- **Open:** whether some 2015 loans with 60-month terms were still running and were dropped.

**Status:** Accepted.

## D-003: Raw data is read-only (2026-12-19)

**Decision.** Files in `data/raw/` are never edited.

**Reason.** Cleaning choices must be visible, reviewable and reversible.

**Consequences**

- All cleaning is code that reads `data/raw/` and writes `data/processed/`.

**Status:** Accepted.

## D-004: Typed Parquet is the working copy (2026-12-19)

**Decision.** Load the CSV once, with an explicit type for every column and `issue_d` parsed as a date, and save it as `data/processed/loans_typed.parquet`. No values change at this step.

**Reason.** CSV loses types and is slow to read. Explicit types fail loudly on unexpected values instead of guessing.

**Consequences**

- Later steps read the 34 MB Parquet file.
- Rows, defaults and total loan amount must reconcile exactly with the CSV.

**Status:** Accepted.

## D-005: Target is the dataset's charge-off flag (2026-12-19)

**Question.** Can the target follow the regulatory default definition (CRR Art. 178, 90 days past due)?

**Evidence**

- `Default` is 1 for charged off and 0 for fully paid. There is no payment history from which to rebuild a 90-days-past-due flag.
- Lending Club charges loans off later, typically after 120 days or more.

**Decision.** Use `Default` as the target.

**Consequences**

- Some loans that recovered after 90 days past due count as good here but would be defaults under CRR Art. 178, so predicted PDs are likely lower than regulatory PDs.
- This is stated as a limitation in the model card.

**Status:** Accepted.

## D-006: Drift between training years and the test year is a finding (2026-12-19)

**Evidence**

- The default rate by issue quarter rises smoothly from 2012 to 2015. It averages 17.2% in 2012-2014 (training) and 20.2% in 2015 (test).

**Decision.** Treat the level shift as a finding, not something to tune away.

**Consequences**

- A model fitted on 2012-2014 is expected to under-predict 2015 PDs.
- Calibration and population stability (PSI) are checked on 2015 and reported as they are. The test year is never used for fitting.

**Status:** Accepted.

## D-007: Model inputs are application-time columns only (2026-12-19)

**Decision.** The model may use 8 columns: revenue, dti_n, loan_amnt, fico_n, experience_c, emp_length, purpose and home_ownership_n.

**Reason.** Each one is known when the application arrives and means the same thing in every year.

**Consequences**

- `check_features()` stops any training run that receives another column. Changing the list means changing this decision and the tests.

**Status:** Accepted. Updated by D-010 and D-014.

## D-008: Excluded columns; geography for fairness checks only (2026-12-19)

**Evidence**

- `desc` measures the issue year: it is filled in for 59% of loans in 2012 and 0% in 2015.
- `title` repeats `purpose` as free text.
- `int_rate`, `grade` and `sub_grade` are the lender's own risk view and copy its old model.
- `addr_state` and `zip_code` can act as proxies for protected groups.

**Decision.**

- Exclude `desc`, `title`, `id` and `issue_d` as features.
- Never allow `int_rate`, `grade` or `sub_grade`.
- Keep `addr_state` and `zip_code` out of the model and use them only for fairness diagnostics.

**Consequences**

- The model gives up some apparent accuracy in exchange for performance that holds in a later year and can be defended to a regulator.
- The full table is in `docs/leakage_audit.md`.

**Status:** Accepted.

## D-009: Cleaning rules are learned on training years only (2026-12-19)

**Evidence**

- The training years have no missing values, but 2015 has values that training never saw: 70 loans with dti above 40 (the limit appears to have been relaxed) and a new purpose, "educational".
- Loans with employment length "NI" (not informed) default at 22.1%, against about 17% overall, so the missingness carries information.

**Decision.** `Cleaner.fit()` learns these rules from 2012-2014 and `transform()` applies them to every year:

- dti is clipped to the training range, 0 to 39.99.
- Income is capped at the training 99.9th percentile, 500,000.
- Employment length "NI" stays a level of its own.
- Category levels with fewer than 1,000 training loans, or unseen in training, go to a fallback: "other" for purpose and RENT for home ownership.
- Loan amount and FICO are not changed.

**Consequences**

- No loans are dropped: 786,816 rows and 146,631 defaults, before and after.
- Rules chosen on 2015 would make the test dishonest. The learned rules are saved to `reports/tables/cleaning_rules.json`.

**Status:** Accepted.

## D-010: experience_c is dropped (2026-12-19)

**Evidence.** `experience_c` equals 1 for all 411,273 training loans.

**Decision.** Remove it. The model uses 7 columns.

**Consequences**

- It is listed as excluded in `src/leakage.py`, and a test rejects it.

**Status:** Accepted. Updates D-007.

## D-011: Time-fold validation and two baselines (2026-12-23)

**Question.** How should models be compared so that the score reflects their use on later applications?

**Evidence**

- A lender scores applications that arrive after the model was built. A random split would let later loans inform the model.
- Half-year steps give four folds, each with at least 53,000 validation loans. Yearly steps give only two folds, and quarterly steps make the early folds small.
- FICO alone reaches Gini 0.16 and KS 0.12, with Brier 0.139 against 0.141 for the constant baseline. Its Gini varies by 0.01 across folds while the validation default rate rises from 15.7% to 19.1%.

**Decision.**

- Use four expanding-window folds within 2012-2014. Each trains on every loan issued before a cut-off and validates on the next half-year: 2013 H1, 2013 H2, 2014 H1 and 2014 H2.
- Measure ranking with ROC-AUC and Gini, PR-AUC and KS, and probability quality with the Brier score.
- Every model must beat two baselines: the training default rate given to everyone, and a logistic regression on FICO alone.
- 2015 stays locked until the final out-of-time test.

**Consequences**

- `src/validation.py` raises an error if a loan issued after 2014 reaches the folds.
- Brier and PR-AUC depend on the default rate, so models are compared within a fold, not across folds.
- Results are in `reports/tables/baseline_cv.csv` and `baseline_summary.csv`.

**Status:** Accepted.

## D-012: WoE binning rules and feature shortlist (2026-12-23)

**Evidence**

- Training IV: FICO 0.104, dti 0.058, income 0.038, loan amount 0.029, purpose 0.018, home ownership 0.017, employment NI 0.005.
- Bins fitted on each fold's past give almost the same IV on the next half-year (FICO 0.098 against 0.104), so they are not overfitted.
- Pooling the small purposes costs little IV: 0.018, against 0.020 with all 12 levels.
- Employment length shows no trend by years. Splitting it into NI and informed keeps the same IV (0.0054) in 2 bins.

**Decision.**

- Bin on training loans only. Start from 20 quantile bins with at least 5% of loans per bin, then merge numeric bins until the default rate moves in one direction.
- Sort categories by default rate and pool small levels. Bin employment length as NI against informed.
- The core features are FICO, dti, income and loan amount. Purpose, home ownership and employment NI are on trial: each is kept only if it raises cross-validated Gini and has the expected sign.

**Consequences**

- The binner is refitted inside every fold.
- Tables are in `reports/tables/woe_tables.csv`, `iv_ranking.csv` and `iv_by_fold.csv`.

**Status:** Accepted. The core is updated by D-014.

## D-013: Logistic scorecard is the benchmark model (2026-12-23)

**Evidence**

- Cross-validated Gini is 0.281 (KS 0.202, Brier 0.136), against 0.162 for FICO alone.
- Each trial feature raised Gini in all 4 folds with the expected sign: purpose +0.006, home ownership +0.004 and employment NI +0.002.
- Once income is in the model, loan amount earns almost as many points as FICO (31 against 34).

**Decision.**

- The benchmark is an unpenalised logistic regression on the WoE values of all 7 features. Bins and model are refitted inside every fold.
- Points are scaled so that 600 means odds of 50:1 and every 20 points doubles the odds. An unseen or missing value scores as average risk (WoE 0).
- Every run is logged in a local MLflow store (`mlflow.db`, git-ignored) with telemetry switched off.

**Consequences**

- Later models must beat the benchmark on the same folds.
- Tables are in `reports/tables/scorecard_points.csv`, `scorecard_cv.csv` and `scorecard_trial.csv`.
- Loan size relative to income is tested next (D-014).

**Status:** Accepted. The feature set is updated by D-014.

## D-014: Loan-to-income replaces loan amount and income (2026-12-23)

**Question.** Does loan size carry risk on its own, or relative to income?

**Evidence**

- Loan-to-income has the highest IV of any feature: 0.124, against 0.104 for FICO. Default rises steadily from 10% to 27% across its bins.
- Using it in place of loan amount raised cross-validated Gini from 0.281 to 0.286 in all 4 folds.
- With the ratio in the model, income's coefficient is +0.06, the wrong sign (the others range from -0.6 to -1.0). Dropping income changes Gini by less than 0.001 in every fold.
- Monthly debt payment adds 0.0004 Gini, with a wrong sign.

**Decision.**

- The scorecard uses 6 features: FICO, dti, loan-to-income, purpose, home ownership and employment NI.
- Ratios, WoE binning and logistic regression run in one sklearn pipeline, fitted inside every fold.
- Monthly debt payment is rejected.

**Consequences**

- The benchmark to beat is now Gini 0.286 (KS 0.208, Brier 0.136).
- The ratio is built from each application's own values and learns nothing from the data, so it cannot carry information across periods. `src/ratios.py` is reused by every later model.
- Instalment-to-income, credit history length and revolving utilisation are not in the dataset, so those ratios could not be built.
- Results are in `reports/tables/features_cv.csv`, `features_trial.csv` and `ratio_woe_tables.csv`.

**Status:** Accepted.

## D-015: XGBoost without class weights is the challenger (2026-12-23)

**Question.** Do gradient-boosted trees beat the scorecard on the same information, and do class weights help?

**Evidence**

- Same 6 features (raw values, not WoE), same 4 time folds, fixed settings: 400 trees, learning rate 0.05, shallow trees, seed 42.
- XGBoost reaches Gini 0.292 (KS 0.213, Brier 0.1358) and LightGBM 0.290, against 0.286 for the scorecard. The gains are +0.0065 and +0.0042, both in all 4 folds.
- Class weights (goods per bad, about 4.8) change mean Gini by 0.0001, but raise the mean predicted PD from 0.166 to 0.48 against an observed 0.170, and worsen Brier from 0.136 to 0.238.
- Without weights the mean PD (0.166) is close to the observed rate (0.170), slightly low as expected from the rising default rate (D-006).

**Decision.**

- No class weights: they do not change the ranking, and they destroy the probability level that expected loss and the cut-off depend on.
- Unweighted XGBoost is the challenger taken into tuning. LightGBM is kept as a cross-check.

**Consequences**

- The gain over the scorecard is small (+0.007 Gini). The challenger must keep it after tuning and on the out-of-time year to justify giving up line-by-line points.
- Oversampling is not used either: it shifts probabilities in the same way and duplicates rows.
- Results are in `reports/tables/gbm_cv.csv` and `gbm_summary.csv`; runs are logged in MLflow.

**Status:** Accepted.

## D-016: Monotonic constraints adopted, tuned settings not (2026-12-23)

**Question.** Do monotonic constraints and a hyperparameter search improve the XGBoost challenger (D-015)?

**Evidence**

- Constraints: PD may only fall with FICO and only rise with dti, loan-to-income and missing employment length; purpose and home ownership are free.
- With the default settings, constraints raise mean Gini from 0.292 to 0.297 and lower its spread across folds (0.014 to 0.013).
- An Optuna search (30 trials, TPE sampler, seed 42) on the first three folds finds settings that score 0.297 on all four folds, +0.0003 over the constrained default. On the held-out fold (2014 H2), which the search never saw, the tuned model scores 0.315 against 0.316 for the default.
- Both stay above the scorecard on the held-out fold (0.305).

**Decision.**

- The challenger is XGBoost with monotonic constraints and the default settings from D-015.
- The tuned settings are not adopted: their gain is within noise and does not hold on the held-out fold.

**Consequences**

- The challenger's Gini is 0.297, +0.011 over the scorecard, and every feature moves PD in the direction a credit officer expects.
- The search stays on record as a tested, negative result: `reports/tables/tune_trials.csv`, `tune_summary.csv` and `tuned_params.json`.

**Status:** Accepted.

## D-017: Neural network kept as a comparison, not as the challenger (2026-12-23)

**Question.** Does a neural network (PyTorch) on the same information beat the constrained XGBoost challenger (D-016)?

**Evidence**

- Network: two hidden layers (32 and 16 units), dropout 0.1, Adam, unweighted binary cross-entropy, seed 42. Inputs are the same 6 features, standardised (loan-to-income on a log scale) and one-hot encoded inside each fold.
- Early stopping uses the most recent 10% of each fold's training loans, never the validation half-year; it stops after 4 to 11 epochs.
- Mean Gini 0.2967 (KS 0.217, Brier 0.1356), against 0.2965 for constrained XGBoost and 0.286 for the scorecard. The network is above the scorecard in all 4 folds.
- On the most recent fold (2014 H2) the network scores 0.317 against 0.316 for XGBoost. The gap between the two (0.0002) is far below the spread across folds (about 0.013).
- Mean predicted PD 0.166 against an observed 0.170, so the probability level is sound without weighting.

**Decision.**

- Constrained XGBoost stays the challenger. The network ties it, but offers no guarantee that PD moves in the expected direction with each feature, and tree models have exact, fast SHAP explanations for reason codes.
- The network is kept as a documented comparison and is not taken to the out-of-time test.

**Consequences**

- Boosted trees and a neural network, built very differently, reach the same ceiling (Gini about 0.297) on these 6 features: further gains have to come from more information, not another model type.
- Calibration and the out-of-time test proceed with the scorecard and constrained XGBoost.
- Results are in `reports/tables/mlp_cv.csv` and `mlp_summary.csv`; the run is logged in MLflow.
- On macOS, PyTorch and XGBoost load separate OpenMP runtimes, so the network tests run in their own process.

**Status:** Accepted.

## D-018: Platt scaling on the newest training loans; isotonic not used (2026-12-23)

**Question.** Do the predicted PDs match observed default rates, and should a calibration map be applied?

**Evidence**

- Set-up: in each time fold the model is trained on the older 90% of the training loans; Platt scaling and isotonic regression are fitted on the newest 10%; all versions are scored on the validation half-year.
- Raw models rank and scale well: calibration slope 1.01 (scorecard) and 0.90 (XGBoost), mean PD 0.167 against an observed 0.170. The error is in the level: expected calibration error (ECE) 0.016 and 0.015.
- Platt scaling lowers ECE to 0.009 (scorecard) and 0.010 (XGBoost), brings both slopes to 1.01-1.03, improves Brier slightly (0.1361 to 0.1359; 0.1359 to 0.1356) and leaves Gini unchanged.
- Isotonic regression gives no better ECE than Platt and costs Gini (0.0025 for both models), because its steps tie applicants.
- The map follows the most recent default rate. It helped in three folds (in 2014 H2 the mean PD moved from 0.170 to 0.196 against 0.191 observed) and hurt in one (2014 H1, where the rate rose after a quieter period).

**Decision.**

- Both models are calibrated with Platt scaling fitted on the newest 10% of their training loans.
- Isotonic regression is not used.

**Consequences**

- PD level depends on the credit cycle: calibration can only follow the latest observed rate. The out-of-time result on 2015 (default rate 20.2%) will report the level gap separately from ranking.
- A logistic map keeps the order of applicants, so scorecard points and reason codes are unchanged.
- The binomial test per rating grade (master scale) is the formal check of calibration on 2015.
- Results are in `reports/tables/calibration_cv.csv`, `calibration_summary.csv` and `reports/figures/calibration_reliability.png`.

**Status:** Accepted.

## D-019: Out-of-time result on 2015; constrained XGBoost with Platt scaling is the champion (2026-12-24)

**Question.** Do the choices fixed on 2012-2014 hold on the held-out year, and which model goes forward?

**Evidence**

- Test year 2015: 375,543 loans, default rate 20.2%. Opened once, with the models and calibration fixed in D-014 to D-018; nothing was changed afterwards.
- Gini: constrained XGBoost 0.325, scorecard 0.316, credit score alone 0.183. KS 0.234 and 0.229.
- Gain of XGBoost over the scorecard: +0.0097, 95% paired bootstrap interval 0.0085 to 0.0109 (200 resamples, positive in all).
- Both models rank better on 2015 than in cross-validation (+0.030 Gini), in both half-years (XGBoost 0.312 in H1, 0.335 in H2). The rise follows the trend across the folds (0.283 to 0.316) and is not yet explained.
- Level: Platt scaling lifts the mean PD from 0.178 to 0.191 against 0.202 observed and halves the calibration error (ECE 0.024 to 0.012); slope 1.02, intercept 0.10, so PDs still run about 1 percentage point low.

**Decision.**

- Constrained XGBoost with Platt scaling (D-016, D-018) is the champion model and goes forward to explanations, the rating scale and the cut-off.
- The scorecard stays as the benchmark and the fallback.
- 2015 is not used to recalibrate or refit; the level gap is reported as found.

**Consequences**

- The gain over the scorecard is small but certain on 375,543 loans; whether it is worth the loss of a points table is argued in the model card.
- Open: why ranking improved in 2015. Hypotheses: a wider spread of applicants after the policy loosened (D-010), early outcomes dominating the newest loans (D-002), or more training data. To be checked with the score distribution (PSI) and default rate by score band.
- Results are in `reports/tables/oot_results.csv` and `oot_gini_gain.csv`. Tagged v0.3.0.

**Status:** Accepted.

## D-020: Exact TreeSHAP as the basis for reason codes (2026-12-24)

**Question.** Can the champion model's predictions be explained per applicant reliably enough to give reasons for a decision?

**Evidence**

- Method: exact TreeSHAP from XGBoost (`pred_contribs`), multiplied by the Platt slope (0.949), on a fixed sample of 50,000 loans from 2015. Contributions add up to the calibrated log-odds (largest gap 5e-06).
- Importance (share of mean absolute contribution): loan-to-income 32%, credit score 30%, debt-to-income 16%, purpose 12%, home ownership 8%, employment length not given 2%.
- The scorecard's own contributions (coefficient x WoE) give the same order, every share within 3 percentage points.
- Every constrained feature pushes in the direction set in D-016 (Spearman of value against contribution: credit score -0.996, debt-to-income +0.994, loan-to-income +0.996, employment not given +0.41).
- The feature that raises the PD most is the same in both models for 85.2% of applicants. For XGBoost it is the credit score for 33%, loan-to-income for 25% and debt-to-income for 18%.

**Decision.**

- Reason codes are built from the champion's TreeSHAP contributions: only features that raise the PD, ranked by size.
- No separate SHAP package is used; the explanation comes from the same model object that scores the applicant.

**Consequences**

- The champion's explanations agree with the transparent scorecard, which supports using a boosted model in an explainable process.
- The 14.8% of applicants whose top reason differs between the models are reviewed when the reason codes are written.
- Results are in `reports/tables/shap_importance.csv`, `shap_directions.csv` and `reports/figures/shap_importance.png`.

**Status:** Accepted.

## D-021: Reason codes in English and German, up to four per declined applicant (2026-12-24)

**Question.** Can every declined applicant be given clear, checkable reasons from the champion's TreeSHAP values (D-020)?

**Evidence**

- Rule tested: features whose contribution raises the PD by at least 0.02 log-odds, largest first, at most four; six codes (RC01 to RC06), each text quoting the applicant's own value in English and German.
- Provisional cut-off at the 9% break-even PD: 337,704 of 375,543 applicants in 2015 (89.9%) would be declined.
- Reasons given per declined applicant: none 1.6%, one 15.4%, two 36.6%, three 31.4%, four 15.0%.
- First reason: credit score 35.6%, loan-to-income 27.1%, debt-to-income 17.1%, purpose 10.9%, home ownership 6.3%, employment length not given 1.3%.
- The first reason differs from the scorecard's for 14.9% of declined applicants; most of these are cases where XGBoost names purpose or debt-to-income and the scorecard names the credit score or loan-to-income.

**Decision.**

- Reason codes follow the tested rule: up to four, only features that raise the PD, at least 0.02 log-odds, texts in English and German with the applicant's value.
- A declined applicant with no qualifying reason is not given a generic reason; the case goes to manual review.

**Consequences**

- The texts are in `reports/tables/reason_code_texts.csv`; frequencies and the disagreement table are saved as aggregates only.
- The share without a reason is re-measured at the final cut-off.
- Declining 90% of applicants at the break-even PD is not a workable policy for this portfolio; the cut-off is set with the rating scale.

**Status:** Accepted.

## D-022: Master scale A to G and a cost-based cut-off rule (2026-12-24)

**Question.** How are calibrated PDs turned into rating grades and an approve or decline decision, and do the grades hold on 2015?

**Evidence**

- Seven grades with PD bands fixed before 2015 was read: A below 6%, B 6-9%, C 9-13%, D 13-18%, E 18-25%, F 25-35%, G 35% and above. Every grade holds between 3.6% and 26.1% of the 2015 loans.
- Observed default rates rise with every grade, from 3.8% in A to 40.3% in G.
- One-sided binomial test (too many defaults, alpha 0.01): A, B, C and G pass; D, E and F fail, with default rates 1 to 2 percentage points above the mean PD (16.5% against 15.5%, 23.2% against 21.2%, 31.3% against 29.1%).
- Cut-off at the break-even PD of the problem statement (3% net margin, 45% LGD, PD below 9.1%): 10.3% of 2015 applicants approved, default rate 6.3% among them against 21.8% among the declined; realised profit +19 per applicant against -912 if every applicant were approved.
- The break-even PD, and with it the approval rate, depends strongly on the assumptions: from 5% (3% margin, 60% LGD) to 84% (9% margin, 35% LGD). Approving 70% of applicants breaks even only at a net margin of about 8.7%.
- At equal approval rates the champion approves 6 to 12 fewer defaulters per 10,000 applicants than the scorecard (for example 12.7% against 12.9% at 50% approval).

**Decision.**

- The master scale A to G is adopted as fixed.
- The decision rule is: approve when the calibrated PD is below the break-even PD for the stated margin and LGD. Under the problem statement's assumptions this approves grades A and B.
- The margin and LGD are business inputs, not model outputs; the cut-off is reported with its sensitivity grid, not as one number.

**Consequences**

- Grades D to F underestimate risk on 2015, in line with the level gap in D-019. Before use, the calibration is refreshed on the most recent outcomes, and the binomial test per grade is part of monitoring.
- The model's value over the scorecard is about 10 fewer defaults per 10,000 applicants at the same approval rate; the business case states this, not only the Gini gain.
- Results are in `reports/tables/master_scale_2015.csv`, `cutoff_2015.csv`, `cutoff_sensitivity.csv` and `approval_rate_comparison.csv`.

**Status:** Accepted.

## D-023: Fairness screen by geography and population stability (2026-12-24)

**Question.** Does the champion rank, scale and approve applicants alike across regions and states, and did the applicant population shift between training and 2015?

**Evidence**

- The data hold no protected attributes (age, sex, nationality), so a direct test is not possible. Address state, kept out of the model (D-007), serves as a proxy grouping: the four US census regions and the 24 states with at least 5,000 loans in 2015.
- Ranking holds in every group: Gini 0.316 to 0.341 by region and 0.301 to 0.371 by state, against 0.325 overall.
- PD level: the mean PD is below the default rate in three of four regions, by 0.8 to 2.1 percentage points (Northeast largest); the West is on target. The largest state gap is WI at -2.6 points.
- Four-fifths rule at an illustrative 50% approval rate (PD cut-off 0.177): region ratios 0.93 to 1.00; no state below 0.8 (lowest NC at 0.97).
- Four-fifths rule at the break-even cut-off (D-022, PD 0.091): region ratios 0.87 to 1.00; no state below 0.8 (lowest NC at 0.89).
- Score PSI on the rating grades, newest 10% of training loans against 2015: 0.004. Feature PSI, 2012-2014 against 2015: debt-to-income 0.035, credit score 0.005, loan-to-income 0.002.
- Spread of the score (standard deviation of the log-odds): 0.606 in the reference window, 0.618 in 2015.

**Decision.**

- The champion passes the geographic screen at both policies; no group-specific adjustment is made.
- Monitoring uses the score and feature PSI (below 0.1 stable, 0.1 to 0.25 review, above 0.25 action) together with the binomial test per grade (D-022).
- Fairness for protected groups is recorded as untested, not as passed.

**Consequences**

- The higher Gini on 2015 (D-019) is not explained by a population shift: inputs and scores are stable, and the score spread widens by only 2%. Ranking power was already rising across the time folds; the newest fold reached 0.316 (D-016), so 2015 is 0.009 above it. Open: whether this trend continues.
- The PD level gap is portfolio-wide (D-019) rather than regional, which supports one recalibration instead of group-specific ones.
- A protected-attribute test needs data this dataset does not provide; the model card states this as a limitation.
- Results are in `reports/tables/fairness_by_region.csv`, `fairness_by_state.csv` and `stability_psi.csv`.

**Status:** Accepted.
