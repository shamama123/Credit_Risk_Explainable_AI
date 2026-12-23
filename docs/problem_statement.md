# Problem statement

## 1. Context
A consumer lender (for example a bank's instalment-loan team or a consumer-credit fintech) offers unsecured instalment loans. Every application must be approved or rejected quickly, consistently and in a way that can be explained to the applicant and to the supervisor.

## 2. The decision
At application time, estimate each applicant's **probability of default (PD)** and use it to decide: approve or reject. The PD also feeds expected loss (PD × LGD × exposure) and a cut-off chosen on cost, not on accuracy alone.

## 3. Users
| User | Needs from the model |
|---|---|
| Credit officer | A PD for one applicant and the main reasons behind it, in plain language |
| Risk committee | A cut-off, the approval rate and the expected loss it implies |
| Model validation | Evidence that the model is calibrated, stable over time and free of leakage |

## 4. Cost of wrong decisions
The two errors are not equally expensive. Illustrative numbers, using the median loan in the data (12,000) and an assumed loss given default (LGD) of 45%:

| Error | What happens | Approximate cost |
|---|---|---|
| Wrong approval (a defaulter is approved) | Part of the principal is lost | up to 12,000 × 45% ≈ **5,400** |
| Wrong rejection (a good customer is turned away) | The lender loses the net margin on the loan (assumed 3% a year on an average balance of half the loan over 3 years) | ≈ **540** |

One wrong approval costs roughly as much as ten wrong rejections. A cut-off that maximises accuracy would therefore be wrong for the business: the threshold must come from these costs. At these assumptions an applicant is worth approving only if PD is below about 540 / (540 + 5,400) ≈ 9%. Both assumptions are tested with a sensitivity analysis before a cut-off is recommended.

## 5. Regulatory context
| Rule | What it means for this model |
|---|---|
| CJEU SCHUFA ruling (C-634/21, 7 Dec 2023) and GDPR Art. 22 | A score that decisively drives a credit decision is an automated decision; a rejected applicant is owed meaningful reasons. The model must produce per-applicant reason codes. |
| EU AI Act, Annex III 5(b) | Creditworthiness scoring is high-risk AI: data governance, documentation, human oversight and bias checks are required (obligations from 2 Dec 2027). |
| EBA Guidelines on loan origination (EBA/GL/2020/06), applied by BaFin | Automated credit models must be explainable, validated and monitored. |
| CRR Art. 178 | Regulatory default is 90 days past due. The data's target (charged off, usually after more than 120 days) is later; the difference is stated, not hidden. |

## 6. Success criteria
- Beats the logistic WoE scorecard baseline on the 2015 out-of-time test (ROC-AUC/Gini, PR-AUC, KS), or the report explains why the simpler model is still preferred.
- Calibrated: predicted PDs match observed default rates (Brier score, calibration plot, binomial test per rating grade).
- Stable: population stability (PSI) between training years and the test year is acceptable.
- Explainable: every rejection comes with reason codes in English and German.
- Business case: the recommended cut-off is chosen on expected profit, with its assumptions shown next to the number.

## 7. Data and limitations
Lending Club loans issued 2012 to 2015 (786,816 loans, application-time fields only), CC BY 4.0. What this data cannot tell another lender:
- It is US peer-to-peer lending, not a bank's own book, and reflects the economy of 2012 to 2015.
- Only approved loans are observed (no reject inference), so the model learns from a pre-selected population.
- No recovery data: LGD is an assumption (45%), not a model.
- No age or gender fields, so fairness can only be checked on available groups (state, income band, home ownership).
- The default definition differs from CRR Art. 178 (see section 5).
