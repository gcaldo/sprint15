"""
Sprint 15 — Rusty Bargain helpers.

Function bodies fill only the HtDP template holes from docs/sprint15-design.md.
Signatures, purpose statements, and dual-matrix / TrainedResult contracts are locked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Type
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover
    LGBMRegressor = None  # type: ignore

try:
    from catboost import CatBoostRegressor
except ImportError:  # pragma: no cover
    CatBoostRegressor = None  # type: ignore

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None  # type: ignore


# ---------------------------------------------------------------------------
# Data definitions (design §2)
# ---------------------------------------------------------------------------

# A RawListingData is a pandas.DataFrame.
# A FilledListingData is a pandas.DataFrame.
# A RawVehicleData is a pandas.DataFrame.
# An AgedVehicleData is a pandas.DataFrame.
# An AgedFilledData is a pandas.DataFrame.
# A VehicleOnlyData is a pandas.DataFrame.
# A SplitData is a tuple[pd.DataFrame, pd.DataFrame].
# An OHEMatrices is a tuple[pd.DataFrame, pd.DataFrame].
# A NativeMatrices is a tuple[pd.DataFrame, pd.DataFrame].
# A FeatureMatrices is a tuple[OHEMatrices, NativeMatrices].
# A ModelSpec is a dict.
# A TrainedResult is a tuple[str, float, float, float].

RawListingData = pd.DataFrame
FilledListingData = pd.DataFrame
RawVehicleData = pd.DataFrame
AgedVehicleData = pd.DataFrame
AgedFilledData = pd.DataFrame
VehicleOnlyData = pd.DataFrame
SplitData = Tuple[pd.DataFrame, pd.DataFrame]
OHEMatrices = Tuple[pd.DataFrame, pd.DataFrame]
NativeMatrices = Tuple[pd.DataFrame, pd.DataFrame]
FeatureMatrices = Tuple[OHEMatrices, NativeMatrices]
ModelSpec = Dict[str, Any]
TrainedResult = Tuple[str, float, float, float]

TARGET_COL = "Price"

# Always dropped (non-vehicle / non-predictive activity metadata).
ALWAYS_DROP = [
    "DateCrawled",
    "DateCreated",
    "LastSeen",
    "NumberOfPictures",
    "RegistrationMonth",
]

# LOCKED (Aldo, 2026-11-29): DROP PostalCode.
# 8,143 distinct codes; the 50 most common cover only ~3.9% of rows, and 147
# codes appear once. PostalCode is the profile owner's location, not a vehicle
# attribute. Keeping it as a categorical would add thousands of sparse one-hot
# columns with almost no concentrated signal. drop_non_vehicle therefore omits it.
KEEP_POSTAL_CODE = False

# LOCKED (Aldo, 2026-11-29): remove rows with Price == 0
# (~3.04%, 10,772 listings). A zero is not a usable market quote.
DROP_ZERO_PRICE = True

# LOCKED (Aldo, 2026-11-29): LEAVE Power (zeros and values >500 stay).
# About 11.35% of rows have Power == 0. That zero is a useful missingness
# split for trees and gradient boosting. Median Power by VehicleType can fill
# every zero and every Power > 500, but that imputation slightly raises
# LightGBM RMSE. Capping or removing those rows is not used. Linear Regression
# becomes a usable sanity check because of the RegistrationYear window below,
# not because Power is rewritten.
POWER_POLICY = "leave"

# LOCKED (Aldo, 2026-11-29): REMOVE RegistrationYear outside [1960, 2016].
# Every DateCrawled value falls in 2016, so a later registration year is
# impossible and years such as 1000 or 9999 are unrealistic. This window is
# what brings Linear Regression from a blown-up RMSE (~1e11 with raw years)
# down to a few thousand, so LR can serve as the sanity check against boosting.
REGISTRATION_YEAR_MIN = 1960
REGISTRATION_YEAR_MAX = 2016
REGISTRATION_YEAR_POLICY = "remove"


@dataclass
class Vehicle:
    vehicle_type: str
    registration_year: int
    gearbox: str
    power: float
    model: str
    mileage: float
    fuel_type: str
    brand: str
    not_repaired: str
    age: int
    # interpretation: the vehicle-specific features the model is allowed to see


# Column names that belong to a Vehicle (plus target Price for the modeling frame).
_VEHICLE_COLUMNS = [
    "VehicleType",
    "RegistrationYear",
    "Gearbox",
    "Power",
    "Model",
    "Mileage",
    "FuelType",
    "Brand",
    "NotRepaired",
    "age",
    TARGET_COL,
]

CATEGORICAL_COLS = [
    "VehicleType",
    "Gearbox",
    "Model",
    "FuelType",
    "Brand",
    "NotRepaired",
]


def is_categorical(series_or_name, df: pd.DataFrame = None) -> bool:
    """True when the column is object/string/category (or known categorical name)."""
    if isinstance(series_or_name, str):
        if df is not None:
            dtype = df[series_or_name].dtype
        else:
            return series_or_name in CATEGORICAL_COLS or series_or_name == "PostalCode"
        name = series_or_name
    else:
        dtype = series_or_name.dtype
        name = getattr(series_or_name, "name", None)
    if pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        return True
    if name in CATEGORICAL_COLS:
        return True
    if name == "PostalCode" and KEEP_POSTAL_CODE:
        return True
    return False


# ---------------------------------------------------------------------------
# 3.1 fill_unknown
# ---------------------------------------------------------------------------

def fill_unknown(df: RawListingData) -> FilledListingData:
    """Consumes a DataFrame that may contain NaNs in categorical columns.
    Produces a new DataFrame in which every categorical NaN has been replaced
    by the string 'unknown'. Numeric columns are left untouched."""
    # template based on the columns of RawListingData
    # each column is either:
    # – categorical (object/string, may contain NaN)
    # – numeric     (int/float, leave unchanged)

    result = df.copy()

    for col in result.columns:
        if is_categorical(col, result):          # one variant
            result[col] = result[col].fillna("unknown")
        else:                                    # the other variant
            result[col] = result[col]            # leave as-is

    return result


# ---------------------------------------------------------------------------
# 3.2 add_age
# ---------------------------------------------------------------------------

def add_age(df: RawVehicleData) -> AgedVehicleData:
    """Consumes a DataFrame that still contains DateCrawled and RegistrationYear.
    Produces a new DataFrame that contains every original column plus an integer
    column 'age' = year(max(DateCrawled)) - RegistrationYear.
    Does not drop any columns."""
    # template based on RawVehicleData
    # df["DateCrawled"]      : Series of datetimes
    # df["RegistrationYear"] : Series of ints

    crawled = pd.to_datetime(df["DateCrawled"], dayfirst=True, errors="coerce")
    max_year = int(crawled.dt.year.max())          # select the max year from DateCrawled
    ages = max_year - df["RegistrationYear"]       # compute age from max_year and RegistrationYear
    result = df.copy()
    result["age"] = ages.astype(int)               # produce a new DataFrame that contains the age column
    return result


# ---------------------------------------------------------------------------
# 3.3 drop_non_vehicle
# ---------------------------------------------------------------------------

def drop_non_vehicle(df: AgedFilledData) -> VehicleOnlyData:
    """Consumes a DataFrame that still contains user-activity and other
    non-vehicle columns. Produces a new DataFrame containing only the
    vehicle-specific columns (plus the engineered age)."""
    # template based on the compound shape of AgedFilledData
    # and the definition of VehicleOnlyData

    vehicle_columns = [c for c in _VEHICLE_COLUMNS if c in df.columns]
    # PostalCode stays out: KEEP_POSTAL_CODE is locked False (see module comment).
    if KEEP_POSTAL_CODE and "PostalCode" in df.columns:
        if "PostalCode" not in vehicle_columns:
            vehicle_columns = vehicle_columns + ["PostalCode"]
    result = df.loc[:, vehicle_columns].copy()
    return result


def drop_zero_price(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with Price == 0 when DROP_ZERO_PRICE is set (locked).

    Returns a new DataFrame. Power is not modified here.
    """
    if not DROP_ZERO_PRICE or TARGET_COL not in df.columns:
        return df.copy()
    return df.loc[df[TARGET_COL] > 0].copy()


def filter_registration_year(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose RegistrationYear falls outside the locked window.

    When REGISTRATION_YEAR_POLICY is "remove", keep years in
    [REGISTRATION_YEAR_MIN, REGISTRATION_YEAR_MAX] (1960–2016). Power is
    left unchanged.
    """
    if REGISTRATION_YEAR_POLICY != "remove" or "RegistrationYear" not in df.columns:
        return df.copy()
    keep = df["RegistrationYear"].between(REGISTRATION_YEAR_MIN, REGISTRATION_YEAR_MAX)
    return df.loc[keep].copy()


# ---------------------------------------------------------------------------
# 3.4 make_feature_matrices
# ---------------------------------------------------------------------------

def make_feature_matrices(split: SplitData) -> FeatureMatrices:
    """Consumes the train/test pair after filling and aging.
    Produces both the one-hot-encoded matrices and the native-categorical
    matrices, guaranteeing that both encodings are built from identical rows."""
    # template based on SplitData (compound)
    # and on the one-of shape of each column

    train_df, test_df = split

    feature_cols = [c for c in train_df.columns if c != TARGET_COL]
    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    cat_cols = [c for c in feature_cols if is_categorical(c, X_train)]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # --- native matrices: categoricals as pandas category dtype ---
    X_train_native = X_train.copy()
    X_test_native = X_test.copy()
    for col in cat_cols:
        # categories from train; unseen test levels mapped to "unknown"
        # (avoids NaN, which CatBoost rejects for cat_features)
        X_train_native[col] = X_train_native[col].astype(str)
        X_test_native[col] = X_test_native[col].astype(str)
        train_levels = set(X_train_native[col].unique()) | {"unknown"}
        X_test_native.loc[~X_test_native[col].isin(train_levels), col] = "unknown"
        cats = sorted(train_levels)
        X_train_native[col] = pd.Categorical(X_train_native[col], categories=cats)
        X_test_native[col] = pd.Categorical(X_test_native[col], categories=cats)

    native_matrices: NativeMatrices = (X_train_native, X_test_native)

    # --- OHE matrices: fit categories on train, align test ---
    X_train_ohe = pd.get_dummies(X_train, columns=cat_cols, dummy_na=False)
    X_test_ohe = pd.get_dummies(X_test, columns=cat_cols, dummy_na=False)
    # align columns to train (missing → 0, extra test-only → drop)
    X_test_ohe = X_test_ohe.reindex(columns=X_train_ohe.columns, fill_value=0)

    # ensure numeric cols still present (unchanged)
    for col in num_cols:
        assert col in X_train_ohe.columns

    ohe_matrices: OHEMatrices = (X_train_ohe, X_test_ohe)

    return (ohe_matrices, native_matrices)


# ---------------------------------------------------------------------------
# Scaling helper (LR only, after the split — design handover note)
# ---------------------------------------------------------------------------

def scale_numeric_ohe(
    ohe_matrices: OHEMatrices,
    numeric_cols: List[str],
) -> OHEMatrices:
    """Fit StandardScaler on train numeric columns; transform train and test.
    Used exclusively for Linear Regression to avoid leakage."""
    X_train, X_test = ohe_matrices
    cols = [c for c in numeric_cols if c in X_train.columns]
    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[cols] = scaler.fit_transform(X_train[cols])
    X_test_s[cols] = scaler.transform(X_test[cols])
    return (X_train_s, X_test_s)


# ---------------------------------------------------------------------------
# Targets for train_and_evaluate
# (kept outside FeatureMatrices so the locked signature stays intact)
# ---------------------------------------------------------------------------

_Y_TRAIN: pd.Series | None = None
_Y_TEST: pd.Series | None = None


def set_targets(y_train: pd.Series, y_test: pd.Series) -> None:
    """Register held-out targets used by train_and_evaluate (design signature
    takes only spec + FeatureMatrices; y lives here)."""
    global _Y_TRAIN, _Y_TEST
    _Y_TRAIN = y_train
    _Y_TEST = y_test


# ---------------------------------------------------------------------------
# 3.5 train_and_evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate(spec: ModelSpec,
                       matrices: FeatureMatrices) -> TrainedResult:
    """Consumes a model specification and the dual feature matrices.
    Fits the model on the appropriate training matrix (OHE or native),
    times the fit and a subsequent predict, and returns a self-describing
    result (model_name, RMSE, train_seconds, predict_seconds)."""
    # template based on the compound shape of ModelSpec
    # and the one-of shape of the matrix-kind flag

    if _Y_TRAIN is None or _Y_TEST is None:
        raise RuntimeError("Call set_targets(y_train, y_test) before train_and_evaluate")

    y_train = _Y_TRAIN
    y_test = _Y_TEST

    name = spec["name"]                # from spec
    estimator_cls = spec["estimator"]  # from spec
    params = dict(spec["params"])      # from spec
    use_native = bool(spec["use_native"])  # from spec

    ohe_matrices, native_matrices = matrices

    if use_native:
        X_train, X_test = native_matrices  # native matrices
    else:
        X_train, X_test = ohe_matrices     # OHE matrices

    # Linear Regression: scale numeric columns of the OHE matrix only (after split)
    if name == "LinearRegression" and not use_native:
        known_num = [
            c
            for c in ["RegistrationYear", "Power", "Mileage", "age"]
            if c in X_train.columns
        ]
        X_train, X_test = scale_numeric_ohe((X_train, X_test), known_num)

    if use_native and name == "CatBoost":
        # CatBoost wants string/int categories, not pandas NaN in cat columns
        X_train = X_train.copy()
        X_test = X_test.copy()
        cat_cols_fit = [
            c
            for c in X_train.columns
            if is_categorical(c, X_train) or pd.api.types.is_categorical_dtype(X_train[c])
        ]
        for c in cat_cols_fit:
            X_train[c] = X_train[c].astype(str)
            X_test[c] = X_test[c].astype(str)
        cat_idx = [X_train.columns.get_loc(c) for c in cat_cols_fit]
        params.setdefault("cat_features", cat_idx)
        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)
    if use_native and name == "LightGBM":
        params.setdefault("verbose", -1)

    estimator = estimator_cls(**params)

    # fit, time, predict, time, compute RMSE
    t0 = time.time()
    estimator.fit(X_train, y_train)
    train_seconds = time.time() - t0

    t1 = time.time()
    preds = estimator.predict(X_test)
    predict_seconds = time.time() - t1

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    return (name, rmse, train_seconds, predict_seconds)


# ---------------------------------------------------------------------------
# 3.6 build_summary
# ---------------------------------------------------------------------------

def build_summary(results: List[TrainedResult]) -> pd.DataFrame:
    """Consumes the list of self-describing results.
    Produces a DataFrame with columns
    model_name, rmse, train_seconds, predict_seconds
    sorted by ascending RMSE."""
    # template based on list[TrainedResult] (self-referential)

    cols = ["model_name", "rmse", "train_seconds", "predict_seconds"]

    if not results:                          # empty variant
        return pd.DataFrame(columns=cols)
    else:                                    # non-empty variant
        first = results[0]
        rest = results[1:]
        rows = [first]
        # recur on rest
        rows.extend(rest)
        # combine and sort by RMSE (stable for ties)
        out = pd.DataFrame(rows, columns=cols)
        return out.sort_values("rmse", ascending=True, kind="mergesort").reset_index(
            drop=True
        )


# ---------------------------------------------------------------------------
# 4. MODEL_SPECS (locked hyperparameters from Scope of Work §2.2)
# ---------------------------------------------------------------------------

def _require(cls: Type, label: str) -> Type:
    if cls is None:
        raise ImportError(f"{label} is not installed in this environment")
    return cls


MODEL_SPECS: List[ModelSpec] = [
    {
        "name": "LinearRegression",
        "estimator": LinearRegression,
        "params": {},
        "use_native": False,
    },
    {
        "name": "DecisionTree",
        "estimator": DecisionTreeRegressor,
        "params": {"max_depth": 15, "min_samples_leaf": 5, "random_state": 42},
        "use_native": False,
    },
    {
        "name": "RandomForest",
        "estimator": RandomForestRegressor,
        "params": {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 5,
            "random_state": 42,
            "n_jobs": -1,
        },
        "use_native": False,
    },
    {
        "name": "LightGBM",
        "estimator": _require(LGBMRegressor, "lightgbm"),
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "random_state": 42,
        },
        "use_native": True,
    },
    {
        "name": "CatBoost",
        "estimator": _require(CatBoostRegressor, "catboost"),
        "params": {
            "iterations": 100,
            "learning_rate": 0.1,
            "depth": 6,
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
        },
        "use_native": True,
    },
    {
        "name": "XGBoost",
        "estimator": _require(XGBRegressor, "xgboost"),
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 6,
            "random_state": 42,
            "objective": "reg:squarederror",
            "n_jobs": -1,
        },
        "use_native": False,
    },
]
