# Scope of Work: TripleTen Sprint 15 — Rusty Bargain Insta-Quote Feature

**Project:** Machine Learning model to predict used-car market value for Rusty Bargain’s app.  
**Goal:** Complete the TripleTen assignment requirements.  
**Date:** 2026-11-27 (updated with finalized execution plan)

## 1. Business Context & Objective
Rusty Bargain is a used-car sales service building an app that gives customers an instant market-value quote for their vehicle.  
We must build a model that predicts **Price** (euros) from vehicle features.  

Rusty Bargain cares about:
- Prediction quality
- Prediction speed
- Training time

## 2. Requirements (from Project Instructions)

### 2.1 Data
- Download and examine `/datasets/car_data.csv` (link provided in the brief).
- Features: DateCrawled, VehicleType, RegistrationYear, Gearbox, Power, Model, Mileage, RegistrationMonth, FuelType, Brand, NotRepaired, DateCreated, NumberOfPictures, PostalCode, LastSeen.
- Target: Price.

### 2.2 Modeling
- Train **different** models with hyperparameter tuning. (Several gradient-boosting implementations do not count as “different models” from each other; the required comparison is Gradient Boosting methods versus Random Forest, Decision Tree, and Linear Regression.)
- Primary comparison goal: Gradient Boosting methods vs Random Forest, Decision Tree, and Linear Regression.
- Locked model set (agreed):
  - Linear Regression (sanity check)
  - Decision Tree (`max_depth=15`, `min_samples_leaf=5`)
  - Random Forest (`n_estimators=100`, `max_depth=15`, `min_samples_leaf=5`)
  - LightGBM (`n_estimators=100`, `learning_rate=0.1`, `num_leaves=31`)
  - CatBoost (`iterations=100`, `learning_rate=0.1`, `depth=6`)
  - XGBoost (`n_estimators=100`, `learning_rate=0.1`, `max_depth=6`)
- Hyperparameters are **light, intentional choices** (documented in the notebook; no exhaustive search). For LightGBM, a second light set may be shown if useful for the comparison.

### 2.3 Evaluation
- Metric: **RMSE** (RECM).
- Analyze both **quality** and **speed** (prediction speed + training time).
- Linear Regression serves as a sanity check: if Gradient Boosting is worse than LR, something is wrong.
- Use Jupyter’s cell-timing command (`%%time` or `time.time()`).
- All models trained and tested on the same 75/25 train/test split (`random_state=42`).

### 2.4 Technical Notes
- Handle categorical encoding correctly:
  - OHE version of the feature matrix for Linear Regression, Decision Tree, Random Forest, and XGBoost.
  - Native-categorical version for LightGBM and CatBoost.
- Light, intentional hyperparameter choices only (documented; no exhaustive search).
- Keep code clean, avoid duplication, maintain clear project structure.
- If memory issues appear, delete unused variables (`del`).

## 3. Deliverables
1. Structured Jupyter Notebook containing:
   - Data download / loading and examination
   - Exploration (Price box plot, correlation heatmap, pairplot, PostalCode value counts, missing-value summary, extreme-value analysis with documented decision, user-vs-vehicle justification)
   - Preprocessing (fill categoricals with “unknown”, add vehicle age, drop non-vehicle columns, train/test split, scale numerics for Linear Regression only after the split, dual feature matrices)
   - Model training and timing (light, intentional hyperparameter choices documented)
   - Speed and quality comparison (table + narrative analysis that recommends a model based on RMSE, train time, and predict time)
   - Clear findings and conclusions
2. Clean, readable code that follows the evaluation criteria (structure, no duplication, documented choices).

## 4. Finalized Execution Plan

### Features & Preprocessing
- Exploration includes: Price box plot, correlation heatmap (numeric), pairplot (selected features + Price), PostalCode value counts, missing-value summary, and explicit justification of user-data vs vehicle-specific data.
- Drop non-vehicle columns after documentation: DateCrawled, DateCreated, LastSeen, NumberOfPictures, RegistrationMonth.
- Drop PostalCode unless value counts reveal a clear, limited set of useful regions (keep as categorical only in that case).
- Fill all categoricals with the dedicated category `"unknown"`.
- Add one engineered feature: `age = year(max(DateCrawled)) - RegistrationYear`.
- Explicitly quantify extreme values in `Power` and `RegistrationYear` (and any other columns that show clear impossibility) and document a decision: cap, remove, or leave untouched, with justification. The final decision is made by the user during implementation.
- Scale numeric features only for Linear Regression (applied after the train/test split to avoid leakage).
- After the 75/25 split, produce two matrices:
  - One-Hot Encoded version (for LR, DT, RF, XGBoost)
  - Native-categorical version (for LightGBM and CatBoost)

### Notebook Structure (two levels)
1. **Data load & first look**  
   1.1 Load CSV  
   1.2 Shape, dtypes, head, describe  

2. **Exploration**  
   2.1 Missing-value summary  
   2.2 Price box plot  
   2.3 Correlation heatmap (numeric)  
   2.4 Pairplot (selected features + Price)  
   2.5 PostalCode value counts & decision  
   2.6 Extreme-value analysis (Power, RegistrationYear, and any other columns showing clear impossibility) with documented decision  
   2.7 Column-drop justification (user vs vehicle data)  

3. **Preprocessing**  
   3.1 Fill categoricals with “unknown”  
   3.2 Add vehicle age from max(DateCrawled)  
   3.3 Drop non-vehicle columns  
   3.4 Train/test split (75/25, seed 42)  
   3.5 Scale numeric features for Linear Regression only (after the split)  
   3.6 Create OHE matrix and native-categorical matrix  

4. **Model training & timing**  
   4.1 Linear Regression  
   4.2 Decision Tree  
   4.3 Random Forest  
   4.4 LightGBM  
   4.5 CatBoost  
   4.6 XGBoost  

5. **Comparison & findings**  
   5.1 Summary table (RMSE, train time, predict time)  
   5.2 Analysis of quality vs speed  
   5.3 Narrative paragraph that discusses the results and recommends a model (or shortlist) based on the three criteria: training time, prediction time, and RMSE  
   5.3 Conclusions for Rusty Bargain  

## 5. In Scope
- Full data examination and the preprocessing steps listed above
- Training and comparison of the six locked models
- RMSE evaluation + training-time and prediction-time measurements
- Written findings that address quality, speed, and training time
- Meeting all explicit evaluation criteria from the brief

## 6. Out of Scope
- Deploying a production API or web app
- Extensive feature engineering beyond the single `age` column
- Full production-grade hyperparameter optimization
- Model serving or monitoring
- KNN or any other models outside the locked set

## 7. Success Criteria
The project is successful when a reviewer can confirm:
- All instruction steps were followed
- Data preparation is explained and reasonable (including the documented decision on extreme values)
- Appropriate models and hyperparameters were considered (light, intentional choices are documented)
- Code is not duplicated and is well-structured
- Findings are clear and include a recommendation that weighs RMSE, training time, and prediction time
- Project structure and code cleanliness are maintained

These map directly to the evaluation criteria in the official project description.

---
*This Scope of Work is derived from the official Sprint 15 project description and the finalized decisions reached during plan grilling.*
