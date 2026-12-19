# Decisions

Each decision records what was decided, why, and what follows from it.

## D-001 Data source: Lending Club granting-model dataset (Zenodo)
- **Decision:** use the Lending Club dataset for granting models (Zenodo, DOI 10.5281/zenodo.11295916, CC BY 4.0).
- **Reason:** clear open licence, 1.35M loans, application-time fields only, and issue dates that allow an out-of-time test.
- **Consequence:** the data is never committed; `src/credit_risk/download.py` fetches it and checks its MD5. US data, so limitations are stated for a German use case.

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
