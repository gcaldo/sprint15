# Sprint 15 Design — Rusty Bargain Insta-Quote

**Project:** TripleTen Sprint 15 — Rusty Bargain used-car price prediction  
**Companion document:** `SCOPE_OF_WORK.md`  
**Status:** Shared understanding confirmed. Function bodies are deliberately left as holes for implementation in Cursor.  
**Date:** 2026-11-29

This document records the program design produced by walking the HtDP function design recipe. Every function listed below has its data definitions, signature, purpose statement, stub, functional examples, and data-driven template locked. Implementation fills only the holes in the templates.

---

## 1. Global Decisions

- Primary artifact is a structured Jupyter notebook that follows the section outline in the Scope of Work.
- Every non-trivial step is extracted into a named function designed with the full six-step recipe.
- Signatures and purpose statements use the names from the data definitions below.
- `Vehicle` is represented as a `@dataclass`.
- Categorical missing values are filled with the literal string `"unknown"` (numeric columns left untouched). This policy is recorded so later iterations may explore alternatives (e.g. mode imputation).
- Notebook section 2.1 contains a brief survey of missing values for both categorical and numerical columns.
- Dual feature matrices are produced by a single function.
- Scaling is applied only to the numeric columns of the OHE matrix that is fed to Linear Regression.
- Six models are expressed as one constant list of `ModelSpec` values.
- `TrainedResult` is self-describing: `(model_name, rmse, train_seconds, predict_seconds)`.
- Implementation of all function bodies is delegated to Cursor.

---

## 2. Data Definitions

```python
from dataclasses import dataclass
import pandas as pd

# A RawListingData is a pandas.DataFrame.
# interpretation: the DataFrame immediately after load,
# containing every original column (including categoricals that may be NaN).

# A FilledListingData is a pandas.DataFrame.
# interpretation: a RawListingData in which every categorical column
# has had its NaNs replaced by the string "unknown".
# Numeric columns are unchanged.

# A RawVehicleData is a pandas.DataFrame.
# interpretation: each row is one listing still containing
# DateCrawled (datetime) and RegistrationYear (int),
# plus every other original column.

# An AgedVehicleData is a pandas.DataFrame.
# interpretation: a RawVehicleData that also contains an integer
# column "age" computed as year(max(DateCrawled)) - RegistrationYear.

# An AgedFilledData is a pandas.DataFrame.
# interpretation: the DataFrame after fill_unknown and add_age,
# still containing every original column plus "age".

# A VehicleOnlyData is a pandas.DataFrame.
# interpretation: an AgedFilledData from which the non-vehicle columns
# (DateCrawled, DateCreated, LastSeen, NumberOfPictures, RegistrationMonth,
# and PostalCode unless kept) have been dropped.
# Remaining columns are exactly those that belong to a Vehicle.

# A SplitData is a tuple[pd.DataFrame, pd.DataFrame].
# interpretation: (train_df, test_df) after the 75/25 split,
# already filled and aged, still containing the original categorical columns.

# An OHEMatrices is a tuple[pd.DataFrame, pd.DataFrame].
# interpretation: (X_train_ohe, X_test_ohe) — one-hot encoded features,
# ready for Linear Regression, Decision Tree, Random Forest, and XGBoost.

# A NativeMatrices is a tuple[pd.DataFrame, pd.DataFrame].
# interpretation: (X_train_native, X_test_native) — features with categoricals
# left as pandas categorical dtype, ready for LightGBM and CatBoost.

# A FeatureMatrices is a tuple[OHEMatrices, NativeMatrices].
# interpretation: the pair of matrix pairs returned by make_feature_matrices.

# A ModelSpec is a dict.
# interpretation: the name of the model, the estimator class,
# the hyper-parameter dict given in the Scope of Work, and a flag indicating
# whether it consumes the OHE matrices or the native matrices.

# A TrainedResult is a tuple[str, float, float, float].
# interpretation: (model_name, rmse, train_seconds, predict_seconds)
# measured on the held-out test set.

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
```

---

## 3. Function Designs

### 3.1 `fill_unknown`

**Signature & purpose**
```python
def fill_unknown(df: RawListingData) -> FilledListingData:
    """Consumes a DataFrame that may contain NaNs in categorical columns.
    Produces a new DataFrame in which every categorical NaN has been replaced
    by the string 'unknown'. Numeric columns are left untouched."""
```

**Stub**
```python
def fill_unknown(df: RawListingData) -> FilledListingData:
    """..."""
    return df.copy()  # stub
```

**Functional examples (Step 3)**
- Three-row frame with at least one NaN in `VehicleType`, one NaN in `Gearbox`, and one fully-populated row → those NaNs become `"unknown"`, numeric column unchanged.
- Frame with no NaNs at all → identical result (identity).
- Frame in which every categorical value is NaN → all become `"unknown"`.

**Template (Step 4)**
```python
def fill_unknown(df: RawListingData) -> FilledListingData:
    # template based on the columns of RawListingData
    # each column is either:
    # – categorical (object/string, may contain NaN)
    # – numeric     (int/float, leave unchanged)

    result = df.copy()

    for col in result.columns:
        if is_categorical(col):          # one variant
            result[col] = ...            # hole: fill NaNs with "unknown"
        else:                            # the other variant
            result[col] = ...            # hole: leave as-is

    return result
```

---

### 3.2 `add_age`

**Signature & purpose**
```python
def add_age(df: RawVehicleData) -> AgedVehicleData:
    """Consumes a DataFrame that still contains DateCrawled and RegistrationYear.
    Produces a new DataFrame that contains every original column plus an integer
    column 'age' = year(max(DateCrawled)) - RegistrationYear.
    Does not drop any columns."""
```

**Stub**
```python
def add_age(df: RawVehicleData) -> AgedVehicleData:
    """..."""
    return df.copy()  # stub
```

**Functional examples**
- Three-row frame, all `DateCrawled` in 2016, `RegistrationYear` = 2010, 2000, 1990 → ages 6, 16, 26.
- One-row frame.
- Frame whose maximum `DateCrawled` year is 2017 → ages increase by one relative to a 2016 reference.

**Template**
```python
def add_age(df: RawVehicleData) -> AgedVehicleData:
    # template based on RawVehicleData
    # df["DateCrawled"]      : Series of datetimes
    # df["RegistrationYear"] : Series of ints

    max_year = ...          # select the max year from DateCrawled
    ages     = ...          # compute age from max_year and RegistrationYear
    result   = ...          # produce a new DataFrame that contains the age column
    return result
```

---

### 3.3 `drop_non_vehicle`

**Signature & purpose**
```python
def drop_non_vehicle(df: AgedFilledData) -> VehicleOnlyData:
    """Consumes a DataFrame that still contains user-activity and other
    non-vehicle columns. Produces a new DataFrame containing only the
    vehicle-specific columns (plus the engineered age)."""
```

**Stub**
```python
def drop_non_vehicle(df: AgedFilledData) -> VehicleOnlyData:
    """..."""
    return df.copy()  # stub
```

**Functional examples**
- Small frame containing both vehicle columns and the columns to be dropped → result contains only vehicle columns (and age), same number of rows.
- Frame that contains none of the columns to be dropped → identity.
- Frame that contains only the columns to be dropped → empty-column result with original number of rows.

**Template**
```python
def drop_non_vehicle(df: AgedFilledData) -> VehicleOnlyData:
    # template based on the compound shape of AgedFilledData
    # and the definition of VehicleOnlyData

    vehicle_columns = ...   # the columns that belong to a Vehicle
    result = ...            # select those columns
    return result
```

---

### 3.4 `make_feature_matrices`

**Signature & purpose**
```python
def make_feature_matrices(split: SplitData) -> FeatureMatrices:
    """Consumes the train/test pair after filling and aging.
    Produces both the one-hot-encoded matrices and the native-categorical
    matrices, guaranteeing that both encodings are built from identical rows."""
```

**Stub**
```python
def make_feature_matrices(split: SplitData) -> FeatureMatrices:
    """..."""
    empty = pd.DataFrame()
    return ((empty, empty), (empty, empty))  # stub
```

**Functional examples**
- Tiny two-row train / one-row test containing one categorical column with two distinct values → OHE version has two binary columns; native version keeps the original column as category dtype.
- Categorical column with only one distinct value.
- Presence of a numeric column → numeric column appears unchanged in both matrices.

**Template**
```python
def make_feature_matrices(split: SplitData) -> FeatureMatrices:
    # template based on SplitData (compound)
    # and on the one-of shape of each column

    train_df, test_df = split

    # for each column:
    #   if categorical → encode two ways
    #   if numeric     → copy

    ohe_matrices    = ...
    native_matrices = ...
    return (ohe_matrices, native_matrices)
```

---

### 3.5 `train_and_evaluate`

**Signature & purpose**
```python
def train_and_evaluate(spec: ModelSpec,
                       matrices: FeatureMatrices) -> TrainedResult:
    """Consumes a model specification and the dual feature matrices.
    Fits the model on the appropriate training matrix (OHE or native),
    times the fit and a subsequent predict, and returns a self-describing
    result (model_name, RMSE, train_seconds, predict_seconds)."""
```

**Stub**
```python
def train_and_evaluate(spec: ModelSpec,
                       matrices: FeatureMatrices) -> TrainedResult:
    """..."""
    return ("stub", 0.0, 0.0, 0.0)  # stub
```

**Functional examples**
- Linear-Regression spec on a tiny OHE matrix with known prices → result begins with `"LinearRegression"`, RMSE finite, timings ≥ 0.
- Native-categorical spec (e.g. LightGBM) on a tiny native matrix.
- Spec whose hyperparameters are the exact locked values from the Scope of Work → those hyperparameters are the ones passed to the estimator.

**Template**
```python
def train_and_evaluate(spec: ModelSpec,
                       matrices: FeatureMatrices) -> TrainedResult:
    # template based on the compound shape of ModelSpec
    # and the one-of shape of the matrix-kind flag

    name        = ...   # from spec
    estimator   = ...   # from spec
    params      = ...   # from spec
    use_native  = ...   # from spec

    if use_native:
        X_train, X_test = ...  # native matrices
    else:
        X_train, X_test = ...  # OHE matrices

    # fit, time, predict, time, compute RMSE
    return (name, rmse, train_seconds, predict_seconds)
```

---

### 3.6 `build_summary`

**Signature & purpose**
```python
def build_summary(results: list[TrainedResult]) -> pd.DataFrame:
    """Consumes the list of self-describing results.
    Produces a DataFrame with columns
    model_name, rmse, train_seconds, predict_seconds
    sorted by ascending RMSE."""
```

**Stub**
```python
def build_summary(results: list[TrainedResult]) -> pd.DataFrame:
    """..."""
    return pd.DataFrame(columns=["model_name", "rmse", "train_seconds", "predict_seconds"])
```

**Functional examples**
- Two-element list with different RMSEs → DataFrame with those two rows in RMSE order.
- Empty list → empty DataFrame with the correct columns.
- List in which two results have identical RMSE → stable order.

**Template**
```python
def build_summary(results: list[TrainedResult]) -> pd.DataFrame:
    # template based on list[TrainedResult] (self-referential)

    if not results:                          # empty variant
        return ...                           # hole: empty DataFrame with the right columns
    else:                                    # non-empty variant
        first = results[0]
        rest  = results[1:]
        # process first
        # recur on rest
        # combine and sort by RMSE
        return ...
```

---

## 4. Constant Model-Spec List

The six locked models appear as one constant:

```python
MODEL_SPECS: list[ModelSpec] = [
    # Linear Regression (OHE, sanity check)
    # Decision Tree (OHE, max_depth=15, min_samples_leaf=5)
    # Random Forest (OHE, n_estimators=100, max_depth=15, min_samples_leaf=5)
    # LightGBM (native, n_estimators=100, learning_rate=0.1, num_leaves=31)
    # CatBoost (native, iterations=100, learning_rate=0.1, depth=6)
    # XGBoost (OHE, n_estimators=100, learning_rate=0.1, max_depth=6)
]
```

Exact hyper-parameter dictionaries are taken from the Scope of Work.

---

## 5. Handover Notes for Cursor

- Fill only the holes marked `...` in the templates.
- Do not alter signatures, purpose statements, or the set of examples.
- Preserve the dual-matrix guarantee and the self-describing `TrainedResult`.
- Apply scaling exclusively to numeric columns of the OHE matrix before Linear Regression.
- Keep the notebook structure identical to the outline in `SCOPE_OF_WORK.md`.
- All timing must use Jupyter’s cell-timing facilities or `time.time()` as required by the Scope of Work.

---

*End of design. Ready for implementation.*
