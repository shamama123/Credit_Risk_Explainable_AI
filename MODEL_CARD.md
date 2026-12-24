# Model Card: Application PD Model for Unsecured Consumer Loans

Documentation of the champion probability-of-default (PD) model, in the structure a model validation function would review: purpose, data, method, performance, explainability, fairness, limitations and monitoring. Every statement refers to a recorded decision in [DECISIONS.md](DECISIONS.md).

## 1. Model summary

| Item | Description |
|---|---|
| Purpose | Estimate, at the time of application, the probability that a new unsecured consumer loan is eventually charged off |
| Champion | XGBoost with monotonic constraints, calibrated by Platt scaling (D-016, D-018, D-019) |
| Benchmark and fallback | Weight-of-evidence logistic scorecard with a points table (D-013, D-014) |
| Inputs | Six application-time features: credit score, debt-to-income, loan-to-income, loan purpose, home ownership, employment length not given |
| Outputs | Calibrated PD, rating grade A to G, up to four reason codes in English and German |
| Training data | 411,273 loans issued 2012 to 2014 (default rate 17.2%) |
| Test data | 375,543 loans issued 2015 (default rate 20.2%), opened once after all modelling choices were fixed |
| Headline result | Out-of-time Gini 0.325 against 0.316 for the scorecard and 0.183 for the credit score alone |
| Status | Research model on public data; not approved for credit decisions |

## 2. Intended use and out-of-scope use

**Intended use**

- Ranking and pricing support for new applications for unsecured consumer instalment loans, under human oversight.
- Demonstrating a validation-ready workflow: time-ordered validation, a locked test year, calibration, explanations and monitoring.

**Out of scope**

- Automated decisions without human review. A declined applicant with no qualifying reason is routed to manual review (D-021).
- Regulatory capital (IRB) estimates: the target is charge-off, not the 90-days-past-due default definition (D-005), and no downturn adjustment is applied.
- Other markets, products or periods without revalidation (Section 10).
- Behavioural scoring of existing customers; only application-time data are used.

## 3. Data

- **Source:** Lending Club loan dataset for granting models (Ariza-Garzón, Sanz-Guerrero and Arroyo Gallardo, 2024), Zenodo, DOI 10.5281/zenodo.11295916, licence CC BY 4.0 (D-001). Data are downloaded with a checksum check and never committed.
- **Population:** loans issued 2012 to 2015; later years are dominated by early outcomes (D-002).
- **Target:** the dataset's charge-off flag (D-005).
- **Split:** training 2012 to 2014 with four expanding half-year folds (2013H1 to 2014H2); out-of-time test 2015 (D-011).
- **Leakage controls:** the lender's own grade and interest rate, free-text fields and post-application fields are excluded and blocked by tests (D-007, D-008). Address state and ZIP code are kept out of the model and used only for fairness checks.
- **Cleaning:** limits and category levels are learned on training years only and applied unchanged to 2015 (D-009, D-010).

**Features**

| Feature | Definition | Constraint in the champion |
|---|---|---|
| Credit score | FICO score at application | PD never rises with a higher score |
| Debt-to-income | Monthly debt payments over monthly income, clipped to 0-40% | PD never falls with a higher ratio |
| Loan-to-income | Loan amount over annual income (D-014) | PD never falls with a higher ratio |
| Purpose | Stated loan purpose, small levels pooled | None |
| Home ownership | Rent, mortgage or own | None |
| Employment length not given | Flag for a missing employment length | PD never falls when the flag is set |

## 4. Methodology

| Step | Choice | Alternatives tested and why they were not chosen |
|---|---|---|
| Benchmark | WoE logistic scorecard, 600 points at odds 50:1, 20 points to double the odds (D-012 to D-014) | - |
| Challenger | XGBoost, default settings with monotonic constraints (D-015, D-016) | LightGBM (Gini 0.290, below XGBoost 0.292); class weights (same ranking, mean PD inflated to 0.48); 30-trial Optuna search (+0.0003, nothing on the held-out fold) |
| Neural network | PyTorch network, two hidden layers, early stopping (D-017) | Ties with XGBoost (Gini 0.297); kept as a comparison only, as it gives no monotonicity guarantee |
| Calibration | Platt scaling fitted on the newest 10% of training loans, model fitted on the older 90% (D-018) | Isotonic regression lowered Gini through ties |

Two very different model families reach the same cross-validated Gini (0.297), which indicates that the limit is the information in six application fields, not the model class (D-017).

## 5. Performance

| Model | Cross-validated Gini (2012-2014) | Out-of-time Gini (2015) | Out-of-time KS |
|---|---|---|---|
| Credit score alone | 0.162 | 0.183 | - |
| Scorecard (benchmark) | 0.286 | 0.316 | 0.229 |
| XGBoost with constraints and Platt scaling (champion) | 0.297 | 0.325 | 0.234 |

- The out-of-time gain over the scorecard is +0.0097, 95% paired bootstrap interval 0.0085 to 0.0109 (200 resamples, all positive) (D-019).
- At equal approval rates the champion approves 6 to 12 fewer defaulters per 10,000 applicants than the scorecard (D-022). This, not the Gini gain alone, is the business case for the more complex model.
- Both models rank better on 2015 than in cross-validation. Ranking was already rising across the folds (0.283 to 0.316); score and feature distributions are stable (PSI below 0.04), so the rise is not a population shift (D-019, D-023).

## 6. Calibration and rating scale

- After Platt scaling the mean PD on 2015 is 19.1% against 20.2% observed; calibration error falls from 0.024 to 0.012 and the slope is 1.02 (D-019). PDs run about 1 percentage point low, consistent with the higher default rate in the test year (D-006).
- Master scale with fixed PD bands (D-022):

| Grade | PD band | Share of 2015 loans | Mean PD | Default rate | Binomial test (alpha 0.01) |
|---|---|---|---|---|---|
| A | below 6% | 3.6% | 4.4% | 3.8% | Pass |
| B | 6-9% | 6.5% | 7.6% | 7.6% | Pass |
| C | 9-13% | 16.1% | 11.2% | 11.4% | Pass |
| D | 13-18% | 25.3% | 15.5% | 16.5% | Fail |
| E | 18-25% | 26.1% | 21.2% | 23.2% | Fail |
| F | 25-35% | 16.9% | 29.1% | 31.3% | Fail |
| G | 35% and above | 5.5% | 40.7% | 40.3% | Pass |

- Default rates rise with every grade. Grades D to F underestimate risk by 1 to 2 percentage points; the calibration is refreshed on recent outcomes before any use.

## 7. Explainability and reason codes

- Explanations are exact TreeSHAP contributions from the champion itself, scaled by the Platt slope, so they add up to each calibrated log-odds (D-020).
- Share of total contribution: loan-to-income 32%, credit score 30%, debt-to-income 16%, purpose 12%, home ownership 8%, employment length not given 2%. The scorecard gives the same order, every share within 3 percentage points.
- Every constrained feature pushes in its intended direction (Spearman correlation of value against contribution at least 0.99 in absolute value for the three numeric features).
- Both models name the same main risk factor for 85% of applicants.
- Reason codes RC01 to RC06: only features that raise the PD by at least 0.02 log-odds, largest first, at most four, each quoting the applicant's own value in English and German (D-021). 98.4% of declined applicants receive at least one reason; the rest go to manual review.

## 8. Decision rule and business impact

- Approve when the calibrated PD is below the break-even PD for the stated net margin and loss given default (D-022).
- Under the stated assumptions (3% margin, 45% LGD) the break-even PD is 9.1%: 10.3% of 2015 applicants are approved, with a 6.3% default rate, and the result is +19 per applicant against -912 if everyone were approved.
- The cut-off is highly sensitive to the assumptions: approval ranges from 5% to 84% across the grid of margins (3-9%) and LGDs (35-60%). A 70% approval rate breaks even only at a net margin of about 8.7%. Margin and LGD are business inputs, not model outputs.

## 9. Fairness and stability

- The data hold no protected attributes (age, sex, nationality), so a direct fairness test is not possible. Geography, kept out of the model, is used as a proxy grouping (D-023).
- Across the four US census regions and the 24 states with at least 5,000 loans in 2015, Gini ranges from 0.30 to 0.37 against 0.325 overall.
- Approval ratios against the most-approved group meet the four-fifths rule at both policies tested: regions 0.93 to 1.00 at 50% approval and 0.87 to 1.00 at the break-even cut-off; no state below 0.8 at either policy.
- PDs are below the observed default rate in three of four regions (by up to 2.1 points); the gap is portfolio-wide, so one recalibration is preferred to group-specific ones.
- Stability between training and 2015: score PSI 0.004; feature PSI 0.035 (debt-to-income), 0.005 (credit score), 0.002 (loan-to-income).

## 10. Limitations

- **US data.** One US platform's portfolio from 2012 to 2015; results do not transfer to another market, product or economic cycle without revalidation.
- **Approved loans only.** Rejected applicants have no outcome, so the model is never tested on them; no reject inference is applied.
- **Leakage pre-removed by the dataset authors.** The dataset keeps application-time fields only, which limits the features available (no instalment, credit history length or revolving utilisation) (D-014).
- **Charge-off target.** Later than the 90-days-past-due definition of CRR Art. 178, so PDs are likely understated for regulatory use (D-005).
- **Assumed LGD.** Loss given default is assumed at 45%, and the net margin at 3%; neither is estimated from the data (D-022).
- **No protected attributes.** Fairness is screened by geography only; protected-group fairness is untested (D-023).
- **Level gap.** PDs run about 1 percentage point low on 2015, and grades D to F fail the binomial test (D-019, D-022).

## 11. Regulatory context

- In the EU, creditworthiness assessment of natural persons is classified as high-risk under the AI Act (Annex III, point 5(b)), which requires data governance, documentation, transparency, human oversight and accuracy monitoring. This card, the decisions log and the reason codes address those themes; they are not a conformity assessment.
- Reason codes support the safeguards for decisions based on automated processing and the right to meaningful information about the logic involved (GDPR Art. 22 and Art. 15(1)(h)), and the expectation that automated credit models are explainable (EBA Guidelines on loan origination and monitoring).
- The validation approach follows common supervisory practice: out-of-time testing, a master scale with binomial tests, and population stability monitoring.

## 12. Monitoring and review

| Check | Frequency | Threshold and action |
|---|---|---|
| Score PSI and feature PSI against the development sample | Monthly | Below 0.1 stable; 0.1 to 0.25 review; above 0.25 investigate and consider redevelopment |
| Gini on matured loans | Quarterly | A fall of more than 0.03 from 0.325 triggers review |
| Binomial test per grade | Quarterly | Two consecutive failures in a grade trigger recalibration |
| Approval ratios by region | Quarterly | Any ratio below 0.8 triggers review of the cut-off and inputs |
| Share of declines with no reason code | Monthly | Above 5% triggers review of the reason-code rule |
| Full revalidation | Annually | Refit and recalibrate on the most recent outcomes |

## 13. Reproduction

All results are rebuilt from the raw file with the scripts listed in the README (stages 1 to 16). Runs are logged locally in MLflow; result tables in `reports/tables/` contain aggregates only.
