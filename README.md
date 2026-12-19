# Credit Risk Modelling & Explainable AI

A probability-of-default (PD) model for consumer loans, framed for a German consumer lender:
calibrated, validated out of time, and explained per applicant with reason codes.

**Status:** in progress. Results and limitations will be added as they are produced.

## Data

Lending Club loan dataset for granting models: 1,347,681 consumer loans issued 2007 to 2018,
application-time fields only. The data is not stored in this repository; the download script
fetches it and verifies its MD5 checksum.

> Ariza-Garzón, M. J., Sanz-Guerrero, M., & Arroyo Gallardo, J. (2024).
> *Lending Club loan dataset for granting models* [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.11295916. Licence: CC BY 4.0.

No individual borrower records are shown in this repository.

## How to run

Requires Python 3.12. On macOS, XGBoost and LightGBM also need OpenMP: `brew install libomp`.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.credit_risk.download      # fetch and verify the data
python -m src.credit_risk.profile_raw   # first look at the raw data
~~~

## Repository structure

~~~
docs/              problem statement
src/credit_risk/   pipeline code (download, profiling, cleaning, models, explanations)
sql/               analytical queries
tests/             pytest tests
reports/figures/   charts used in this README
data/              raw and processed data (git-ignored)
DECISIONS.md       every modelling decision with its reason
MODEL_CARD.md      bank-style model documentation
~~~
