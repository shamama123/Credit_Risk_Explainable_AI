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
python -m src.build_data    # download, verify and rebuild all data and the SQLite database
pytest                      # run the tests
python -m src.run_sql sql/02_default_rate_by_purpose.sql   # run any query
~~~

## Repository structure

~~~
docs/              problem statement, data dictionary, leakage audit
src/               pipeline code, each step run as python -m src.<name>
sql/               numbered SQL queries, run with src/run_sql.py
tests/             pytest tests
reports/tables/    aggregate result tables (no borrower rows)
reports/figures/   charts used in this README
data/              raw and processed data (git-ignored)
DECISIONS.md       every modelling decision with its reason
MODEL_CARD.md      bank-style model documentation
~~~
