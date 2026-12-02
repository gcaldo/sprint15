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

Open `notebooks/rusty_bargain.ipynb` with the `sprint15ML` kernel. The notebook defines every helper itself and does not import a local module.

Spanish copy is the core TripleTen submission: `notebooks/rusty_bargain_es.ipynb` (train-only 3-fold CV for Random Forest and LightGBM; §5.3 table generated from the executed summary). The English notebook is an earlier parallel copy.

`src/rusty_bargain.py` mirrors those helpers for local tests. The notebook does not depend on it.

## Status notes

Locked preprocessing: drop PostalCode, remove `Price == 0`, leave Power as recorded, remove `RegistrationYear` outside 1960–2016.
