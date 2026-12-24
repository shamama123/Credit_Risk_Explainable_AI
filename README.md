# Credit Risk Modelling & Explainable AI

A probability-of-default (PD) model for consumer loan applications: a bank-style scorecard as the benchmark, machine-learning challengers, validation out of time, calibrated probabilities and reason codes that explain each decision to the applicant.

The data are approved Lending Club loans issued 2012 to 2015, so every figure describes that portfolio and its approval policy, not the general population of applicants.

**Status:** complete. The [executive summary](docs/executive_summary.md) gives the findings in one page, the [model card](MODEL_CARD.md) documents the champion model, and a [German summary](#zusammenfassung-deutsch) closes this page. Results are cross-validated on 2012-2014 unless marked as 2015.

## Headline results

| Area | Result |
|---|---|
| Portfolio | 786,816 loans: 411,273 for training (2012-2014, default rate 17.2%) and 375,543 held out for the out-of-time test (2015, default rate 20.2%) |
| Benchmark scorecard | Gini 0.286 (KS 0.208, Brier 0.136) on four time-ordered folds, against 0.162 for the credit score alone |
| Gradient boosting | XGBoost reaches Gini 0.292 and LightGBM 0.290 on the same features and folds, +0.007 and +0.004 over the scorecard in all 4 folds; class weights leave the ranking unchanged but inflate the mean PD from 0.17 to 0.48, so they are not used (D-015) |
| Monotonic constraints and tuning | Constraining XGBoost so that a higher credit score never raises PD, and higher debt ratios never lower it, lifts Gini to 0.297 (+0.011 over the scorecard). A 30-trial Optuna search adds 0.0003 and nothing on the held-out fold, so the default settings are kept (D-016) |
| Neural network | A PyTorch network on the same features and folds reaches Gini 0.297, a tie with constrained XGBoost (gap 0.0002). Two very different model types meet the same ceiling, so the limit is the information in six features. XGBoost is kept because its constraints guarantee the direction of each effect (D-017) |
| Calibration | Both models already rank and scale well (calibration slope about 1); the error is in the PD level. Platt scaling fitted on the newest training loans cuts the calibration error from 0.015 to 0.010 without changing the ranking; isotonic regression costs Gini and is not used (D-018) |
| Out-of-time test (2015) | On 375,543 loans never used for any choice, constrained XGBoost reaches Gini 0.325 and the scorecard 0.316, against 0.183 for the credit score alone. The gain of +0.010 has a 95% bootstrap interval of 0.009 to 0.011. Calibrated PDs average 19.1% against 20.2% observed (D-019) |
| Explanations | Exact TreeSHAP values add up to each calibrated prediction. Loan-to-income (32%) and the credit score (30%) drive most of the PD, and the scorecard gives the same order within 3 points. Both models name the same main risk factor for 85% of applicants (D-020) |
| Reason codes | Each declined applicant gets up to four reasons in English and German, each quoting the applicant's own value. 98.4% of declined applicants receive at least one reason; the rest go to manual review (D-021) |
| Rating scale | Seven grades (A to G) with fixed PD bands; on 2015 the default rate rises from 3.8% in A to 40.3% in G. The binomial test passes in A, B, C and G and fails in D to F, where defaults run 1 to 2 points above the PD (D-022) |
| Fairness and stability | No protected attributes are in the data, so groups are screened by geography. Across 4 census regions and the larger states the champion ranks alike (Gini 0.30 to 0.37) and every region meets the four-fifths rule on approval rates. Score and feature PSI between training and 2015 stay below 0.04, so the higher 2015 Gini is not due to a population shift (D-023) |
| Strongest feature | Loan amount relative to income (information value 0.124, above the credit score at 0.104); default rises from 10% to 27% across its bins |
| Explainability | Six features, each scored in fixed points (600 points = odds of 50:1, +20 points doubles the odds), so every score is a sum of six readable lines |
| Decision threshold | A wrongly approved loan costs about ten times a wrongly declined one, so the break-even PD is about 9%. On 2015 that approves only 10% of applicants (default rate 6.3%), while approving everyone would lose money; a 70% approval rate needs a net margin of about 8.7%. At equal approval rates the champion approves about 10 fewer defaulters per 10,000 applicants than the scorecard (D-022) |

Rows citing D-019 or later are measured on 2015, the out-of-time year, which was opened once after every modelling choice had been fixed. Earlier rows are cross-validated on the training years.

## How the analysis is kept honest

- **Out-of-time design.** Training uses 2012-2014; 2015 stays locked until the final test (D-002, D-011). A code check stops any 2015 loan from reaching training or validation.
- **Time-ordered validation.** Four expanding-window folds, each training on the past and validating on the next half-year (D-011).
- **Leakage audit.** The lender's own grade and interest rate, and free-text fields that reveal the issue year, are excluded and blocked by tests (D-007, D-008).
- **Fitted on training data only.** Cleaning limits, category levels and WoE bins are learned on training loans and refitted inside every fold (D-009, D-012).
- **Baselines first.** Every model must beat the average default rate and a credit-score-only model (D-011).
- **One variable per idea.** Features that add no information once a better feature is in are removed, so reason codes stay clear (D-014).
- **Reproducible runs.** Every model run is logged locally in MLflow with its parameters and fold results.
- **Decisions are recorded.** Every analytical choice, with its evidence and date, is in [DECISIONS.md](DECISIONS.md).

## Data

Lending Club loan dataset for granting models: 1,347,681 consumer loans issued 2007 to 2018, application-time fields only. The data are not stored in this repository; the download script fetches them and verifies the MD5 checksum. No individual borrower records are shown.

Citation: Ariza-Garzón, M. J., Sanz-Guerrero, M., & Arroyo Gallardo, J. (2024). Lending Club loan dataset for granting models [Data set]. Zenodo. https://doi.org/10.5281/zenodo.11295916. Licence: CC BY 4.0.

- **Population:** loans issued 2012 to 2015 (D-002). Later years are dominated by early outcomes because running loans were removed by the dataset authors.
- **Target:** the dataset's charge-off flag (D-005). Regulatory default (CRR Art. 178) is 90 days past due; charge-off comes later, so PDs here are likely lower than regulatory PDs.
- **Train/test boundary:** set once in `src/config.py`.

## Repository layout

| Folder or file | Contents |
|---|---|
| `src/` | Pipeline scripts, each run as `python -m src.<name>`; `config.py`, `leakage.py`, `validation.py`, `woe.py` and `ratios.py` are shared modules |
| `sql/` | Numbered SQL queries, run with `python -m src.run_sql sql/<file>.sql` |
| `tests/` | pytest tests for cleaning, leakage rules, SQL reconciliation, folds, WoE binning, ratios, the scorecard, the boosting models, the network, calibration, the out-of-time test, explanations, reason codes, the rating scale and fairness |
| `reports/tables/` | Aggregate result tables (no borrower rows) |
| `reports/figures/` | Saved figures |
| `docs/` | Problem statement, data dictionary, leakage audit, executive summary |
| `DECISIONS.md` | Decisions log with evidence |
| `MODEL_CARD.md` | Model card: purpose, data, method, performance, explanations, fairness, limitations and monitoring plan |

Data, the SQLite database and the MLflow store stay local and are never committed.

## Getting started

Python 3.12 is assumed. On macOS, XGBoost and LightGBM also need OpenMP (`brew install libomp`). `requirements-lock.txt` holds the exact versions used.

~~~
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.build_data      # download, verify and rebuild all data and the SQLite database
pytest                        # run the tests
~~~

### Rebuild the analysis

Run each script from the repository root. Each script's docstring states what it does and why.

| Stage | Scripts | Produces |
|---|---|---|
| 1. Data | `download`, `profile_raw`, `load`, `population` | Verified raw file, typed Parquet, modelling population, default rate by issue quarter (D-001 to D-006) |
| 2. Leakage and cleaning | `leakage_checks`, `cleaning_checks`, `clean` | Allowed feature list, cleaning rules fitted on training years, clean Parquet (D-007 to D-010) |
| 3. Database and SQL | `build_database`, `run_sql`, `reconcile_sql_pandas` | SQLite database; SQL totals reconciled with pandas |
| 4. Exploration | `eda` | Default rates with Wilson intervals; one-feature ranking by Gini |
| 5. Validation design | `baselines` | Time folds; constant and credit-score baselines (D-011) |
| 6. Scorecard | `woe`, `scorecard` | WoE bins and information value, points table, cross-validated results logged in MLflow (D-012, D-013) |
| 7. Feature pipeline | `features` | Ratio features compared in one fitted pipeline (D-014) |
| 8. Challengers | `gbm` | XGBoost and LightGBM on the same folds, with and without class weights (D-015) |
| 9. Constraints and tuning | `tune` | Monotonic constraints; Optuna search on three folds with the fourth held out (D-016) |
| 10. Neural network | `mlp` | PyTorch network on the same folds, early stopping on training loans only (D-017) |
| 11. Calibration | `calibrate` | Raw, Platt and isotonic PDs compared; reliability chart (D-018) |
| 12. Out-of-time test | `oot` | 2015 results for the whole year and per half-year; bootstrap interval for the Gini gain (D-019) |
| 13. Explanations | `explain` | TreeSHAP contributions, direction checks and comparison with the scorecard (D-020) |
| 14. Reason codes | `reason_codes` | Reason texts in English and German, how often each is given, disagreement with the scorecard (D-021) |
| 15. Rating and cut-off | `rating` | Master scale with binomial tests, cost-based cut-off, sensitivity to margin and LGD, comparison at equal approval rates (D-022) |
| 16. Fairness and stability | `fairness` | Results by census region and state with four-fifths ratios; PSI for the score and each feature (D-023) |

To browse the logged runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Terminology

| English | Deutsch |
|---|---|
| Probability of default (PD) | Ausfallwahrscheinlichkeit |
| Default | Zahlungsausfall |
| Creditworthiness | Kreditwürdigkeit |
| Credit scoring | Kreditscoring |
| Scorecard | Scorekarte |
| Out-of-time validation | Out-of-Time-Validierung |
| Calibration | Kalibrierung |
| Explainable AI | Erklärbare KI |
| Reason code | Ablehnungsgrund |
| Master scale | Masterskala |
| Rating grade | Ratingklasse |
| Cut-off | Annahmegrenze |
| Loss given default (LGD) | Verlustquote bei Ausfall |
| Population stability index (PSI) | Populationsstabilitätsindex |

## Limitations

- **Approved loans only.** Rejected applicants have no outcome, so the model is never tested on them (selection bias).
- **Charge-off, not regulatory default.** The target comes later than 90 days past due, so PDs are likely understated (D-005).
- **Drift is expected.** The 2015 default rate (20.2%) is above the training average (17.2%), so predicted levels are expected to run low on the test year (D-006). The 2015 test confirmed it: calibrated PDs run about 1 percentage point low (D-019).
- **Few application fields.** Instalment, credit history length and revolving utilisation are not in the dataset, so those features could not be built (D-014).
- **Cost assumptions.** Net margin and loss given default are assumptions, not estimates; the cut-off is shown for a grid of values (D-022).
- **No protected attributes.** Age, sex and nationality are not in the data, so fairness is screened only by geography as a proxy; protected-group fairness is untested (D-023).
- **US loans.** The data describe one US lender's portfolio; results do not transfer to another market without revalidation.

## Zusammenfassung (Deutsch)

Dieses Projekt entwickelt ein Modell zur Schätzung der Ausfallwahrscheinlichkeit (PD) für Konsumentenkredite und begründet jede Ablehnung mit nachvollziehbaren Gründen auf Deutsch und Englisch.

- **Daten:** 786.816 genehmigte Lending-Club-Kredite aus den USA (2012 bis 2015, Lizenz CC BY 4.0). Trainiert auf 2012 bis 2014, einmalig getestet auf 2015 (Out-of-Time-Validierung).
- **Modell:** XGBoost mit monotonen Nebenbedingungen und Platt-Kalibrierung; Benchmark ist eine logistische WoE-Scorekarte.
- **Trennschärfe:** Gini 0,325 auf 2015 gegenüber 0,316 für die Scorekarte und 0,183 für den Kreditscore allein. Der Vorsprung ist statistisch gesichert (95-%-Intervall 0,009 bis 0,011); bei gleicher Annahmequote werden rund 10 Ausfälle je 10.000 Antragsteller vermieden.
- **Kalibrierung und Rating:** Masterskala A bis G mit monoton steigenden Ausfallraten (3,8 % bis 40,3 %). In den Klassen D bis F unterschätzt das Modell das Risiko um 1 bis 2 Prozentpunkte; vor einem Einsatz wird neu kalibriert.
- **Erklärbarkeit:** exakte TreeSHAP-Beiträge; bis zu vier Ablehnungsgründe je Antrag, jeweils mit dem Wert des Antragstellers. 98,4 % der Ablehnungen erhalten mindestens einen Grund, die übrigen gehen in die manuelle Prüfung.
- **Annahmegrenze:** wirtschaftlich begründet (Marge 3 %, LGD 45 %, Break-even-PD 9,1 %) und mit einer Sensitivitätsanalyse über Marge und LGD dargestellt.
- **Fairness und Stabilität:** Geschützte Merkmale fehlen in den Daten; ersatzweise wird nach Region und Bundesstaat geprüft, die Vier-Fünftel-Regel ist überall erfüllt. Der PSI liegt unter 0,04.
- **Grenzen:** US-Daten, nur genehmigte Kredite, Zielgröße Abschreibung statt Ausfall nach CRR Art. 178, LGD angenommen, keine Angaben zu Alter oder Geschlecht.

Ausführliche Dokumentation: [Model Card](MODEL_CARD.md), [Executive Summary](docs/executive_summary.md), [Entscheidungsprotokoll](DECISIONS.md).
