# Executive Summary: Explainable PD Model for Consumer Loans

## The question

Can a machine-learning model rank loan applicants better than a bank-style scorecard while remaining calibrated, explainable to each applicant and stable over time, and what is the gain worth?

## The answer

Yes, by a small but certain margin. A gradient-boosting model with monotonic constraints and Platt calibration ranks 2015 applicants better than the scorecard (Gini 0.325 against 0.316, 95% interval for the gain 0.009 to 0.011) and, at the same approval rate, approves about 10 fewer defaulters per 10,000 applicants. Every decline comes with up to four reasons in English and German, and the model's explanations agree with the scorecard's for 85% of applicants. The scorecard remains the benchmark and fallback.

## Key results

| Area | Result | Reference |
|---|---|---|
| Ranking, out of time (2015) | Gini 0.325 (champion), 0.316 (scorecard), 0.183 (credit score alone), on 375,543 loans never used for any choice | D-019 |
| Calibration | Mean PD 19.1% against 20.2% observed; seven rating grades with default rates rising from 3.8% to 40.3% | D-019, D-022 |
| Explainability | Exact TreeSHAP contributions; 98.4% of declined applicants receive at least one reason, the rest go to manual review | D-020, D-021 |
| Decision rule | Approve below the break-even PD; at 3% margin and 45% LGD that is 9.1%, approving 10% of applicants with a 6.3% default rate | D-022 |
| Fairness screen | All census regions and the 24 largest states meet the four-fifths rule on approval rates at both policies tested | D-023 |
| Stability | Score PSI 0.004 and feature PSI at most 0.035 between training years and 2015 | D-023 |

## Success criteria from the problem statement

| Criterion | Result | Met |
|---|---|---|
| Beats the scorecard on the 2015 out-of-time test | Gini +0.0097 with a bootstrap interval excluding zero; KS 0.234 against 0.229 | Yes |
| Calibrated, with a binomial test per grade | Level about 1 percentage point low; grades D to F fail the binomial test | Partly |
| Stable between training years and the test year | All PSI values below 0.1 | Yes |
| Every decline explained in English and German | 98.4% with at least one reason; no generic reasons are issued | Yes |
| Cut-off chosen on expected profit, with assumptions shown | Break-even rule with a sensitivity grid over margin and LGD | Yes, assumption-dependent |

## Findings from the data limitations

Each limitation is a finding about what the results can and cannot support.

- **US data.** The loans come from one US platform in 2012 to 2015. The method transfers to another market; the coefficients, cut-off and grade boundaries do not, and must be re-estimated on the target portfolio.
- **Leakage pre-removed.** The dataset authors kept application-time fields only. This rules out the most common leakage but also removes fields a lender would use (instalment, credit history length, revolving utilisation); two different model families stop at the same Gini, which points to the data, not the model, as the limit (D-017).
- **LGD assumed at 45%.** No recovery data are available, so expected loss and the cut-off rest on an assumption. The approval rate at break-even ranges from 5% to 84% across plausible margins and LGDs; the cut-off is a business decision informed by the model, not a model output.
- **No age or gender.** Protected-group fairness cannot be tested. Geography serves as a proxy and passes, but this is recorded as untested, not as passed (D-023).
- **Approved loans only.** Outcomes exist only for applicants the platform approved, so performance on the full applicant population, and especially on previously declined profiles, is unknown. Reject inference or a controlled test would be needed before use.

## Recommendation

- Use the constrained, calibrated XGBoost model as the champion, with the scorecard as benchmark and fallback.
- Refresh the calibration on the most recent outcomes before any use, to close the level gap in grades D to F.
- Set the cut-off with the business owners of margin and LGD, using the sensitivity grid.
- Monitor score and feature PSI, the binomial test per grade, approval ratios by region and the share of declines without a reason, as set out in the [model card](../MODEL_CARD.md).
