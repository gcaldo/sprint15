# Sprint 15 — Rusty Bargain Insta-Quote

Predict used-car market value (**Price**, euros) for Rusty Bargain. Compares six locked models on RMSE, training time, and prediction speed.

## Setup

```bash
# create the platform-matched env
conda env create -f sprint15-env.yml   # or: micromamba create -f sprint15-env.yml
conda activate sprint15ML
python -m ipykernel install --user --name sprint15ML --display-name "sprint15ML"
```

## Dataset

Place `car_data.csv` at `datasets/car_data.csv` (or `/datasets/car_data.csv`).

Download: https://code.s3.yandex.net/datasets/car_data.csv

## Run

Open `notebooks/rusty_bargain.ipynb` with the `sprint15ML` kernel.

Designed helpers live in `src/rusty_bargain.py` (HtDP templates from the project Design doc).

## Status notes

- **PostalCode: dropped** (locked). **Price == 0 rows: removed** (locked).
- Power policy and RegistrationYear bounds are still open — treat the comparison table as preliminary until those are locked.
