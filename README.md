# Project Title

**Employee Attrition Prediction Using Ensemble Techniques**

# Brief Problem Statement

Employee turnover brings recruiting, onboarding, and productivity costs alongside loss of institutional knowledge. This project builds a **supervised binary classification** system to predict whether an employee will leave (`Attrition = Yes`) or stay (`Attrition = No`) from historical HR data, using four tree-based ensembles: **Gradient Boosting** (primary), **Random Forest**, **AdaBoost**, and **XGBoost**.

Training uses leak-free preprocessing inside scikit-learn pipelines (one-hot encoding fit on training folds only) and imbalance-aware weighting derived strictly from the training split. Evaluation emphasizes **Recall and F1-score for the minority `Yes` class** plus ROC-AUC, because missing a departing employee is generally more costly than flagging a stayer for a supportive check-in.

> **Responsible AI note:** predictions are intended strictly as **decision-support signals** for supportive HR retention planning, never as definitive judgments about individual employees. Protected or sensitive attributes must not be used as a basis for discriminatory employment decisions.

# Summary of Findings

- Dataset: **1,470 rows x 35 columns** (26 numeric `int64`, 9 string), **0 missing values**, **0 duplicate rows**.
- Target imbalance: **1,233 `No` (83.88%)** vs. **237 `Yes` (16.12%)** - accuracy alone is misleading.
- Constant/identifier columns dropped: `EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber` -> **30 modeling features** (7 categorical, 23 numeric).
- Stratified 80:20 split: **1,176 train** (190 `Yes`, 16.16%) / **294 test** (47 `Yes`, 15.99%).
- EDA highlights: median **Age 32.0** for leavers vs. **36.0** for stayers; median **MonthlyIncome $3,202** vs. **$5,204**. Strongest negative numeric correlations with attrition are `TotalWorkingYears` (-0.171), `JobLevel` (-0.169), `YearsInCurrentRole` (-0.161), `MonthlyIncome` (-0.160), `Age` (-0.159); strongest positive is `DistanceFromHome` (+0.078).
- **Best model on the attrition-focused criterion (test F1 for `Yes`): AdaBoost** - **F1 0.5000, Recall 0.7447 (35 of 47 leavers), ROC-AUC 0.7978**, Accuracy 0.7619, Precision 0.3763; confusion matrix **TN 189, FP 58, FN 12, TP 35**.
- Random Forest achieved the highest **Accuracy (0.8333)** and **Precision (0.4773)** but missed more than half of departing employees (**Recall 0.4468**).
- Tuning the primary Gradient Boosting model via 5-fold stratified `RandomizedSearchCV` gave **best CV F1 = 0.5388** (best params: `n_estimators=150`, `learning_rate=0.08`, `max_depth=2`, `min_samples_split=5`, `min_samples_leaf=4`, `subsample=0.85`). On the test set it raised Recall from **0.5319 to 0.5745**, but F1 (**0.4538**) and ROC-AUC (**0.7778**) were slightly below the untuned baseline - small-sample variance on 47 positives.
- Top Gradient Boosting features (predictive importance, **not** causation): `MonthlyIncome` (0.0976), `Age` (0.0739), `DailyRate` (0.0622), `StockOptionLevel` (0.0574), `NumCompaniesWorked` (0.0550), `YearsWithCurrManager` (0.0516), `OverTime_Yes` (0.0508), `YearsAtCompany` (0.0493), `DistanceFromHome` (0.0439), `OverTime_No` (0.0428).

# Detailed Model Findings

## Dataset Profile

| Item | Value |
| --- | --- |
| Saved data path | `HR_Employee_Attrition (1).csv` in notebook (bundled local copy: `HR_Employee_Attrition.csv`, identical 1,470 x 35 data) |
| Raw shape | 1,470 rows x 35 columns (26 `int64`, 9 string) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Target | `Attrition`: No 1,233 (83.88%), Yes 237 (16.12%) |
| Dropped columns | `EmployeeCount`, `Over18`, `StandardHours` (constant), `EmployeeNumber` (identifier) |
| Modeling features | 30 (7 categorical + 23 numeric) |
| Train / test split | 1,176 / 294 (80:20 stratified, `random_state=42`) |

## EDA Highlights

| Finding | Detail |
| --- | --- |
| Median age | Yes: 32.0 vs. No: 36.0 years |
| Median monthly income | Yes: $3,202 vs. No: $5,204 |
| Top negative numeric correlations | `TotalWorkingYears` -0.171, `JobLevel` -0.169, `YearsInCurrentRole` -0.161, `MonthlyIncome` -0.160, `Age` -0.159 |
| Top positive numeric correlations | `DistanceFromHome` +0.078, `NumCompaniesWorked` +0.043, `MonthlyRate` +0.015 |
| Workplace patterns | Visualized by overtime, business travel, satisfaction/work-life balance, department, and job role |
| IQR outlier audit | 114 `MonthlyIncome`, 63 `TotalWorkingYears`, 104 `YearsAtCompany`, 0 `Age` - **retained as valid employee profiles** |

## Preprocessing and Imbalance Handling

| Component | Configuration |
| --- | --- |
| Encoding | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` inside `ColumnTransformer` |
| Numeric features | `passthrough` (no scaling needed for tree ensembles) |
| Leakage control | Preprocessor fitted inside each `Pipeline` on training data; imbalance weights computed from `y_train` only |
| Random Forest | `class_weight='balanced'` |
| AdaBoost / Gradient Boosting | Balanced `compute_sample_weight(class_weight='balanced', y=y_train)` |
| XGBoost | `scale_pos_weight = 986 / 190 = 5.19` (training counts) |

## Model Comparison (hold-out test set, n=294; 47 `Yes`)

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | ROC-AUC | Train Time (s) | Predict Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AdaBoost** | 0.7619 | 0.3763 | **0.7447** | **0.5000** | **0.7978** | 0.5758 | 0.0745 |
| Gradient Boosting | 0.8095 | 0.4237 | 0.5319 | 0.4717 | 0.7851 | 0.6689 | 0.0220 |
| Random Forest | **0.8333** | **0.4773** | 0.4468 | 0.4615 | 0.7902 | 0.6506 | 0.2616 |
| Gradient Boosting (Tuned) | 0.7789 | 0.3750 | 0.5745 | 0.4538 | 0.7778 | 32.2997 | 0.0261 |
| XGBoost | 0.8197 | 0.4348 | 0.4255 | 0.4301 | 0.7724 | 1.0826 | 0.0494 |

Sorted by F1 for `Attrition = Yes`. Configuration: Random Forest (200 trees, depth 12), AdaBoost (150, lr 0.5), Gradient Boosting (150, lr 0.05, depth 3, subsample 0.8), XGBoost (150, lr 0.05, depth 4, subsample 0.8, colsample 0.8).

## Best Model: AdaBoost (confusion matrix)

| | Predicted No | Predicted Yes |
| --- | ---: | ---: |
| **Actual No (247)** | TN = 189 | FP = 58 |
| **Actual Yes (47)** | FN = 12 | TP = 35 |

AdaBoost caught **35 of 47 departures (74.5% recall)** at the cost of 58 false alarms. Random Forest's higher accuracy hides **26 missed departures** (21 of 47 caught, implied by recall 0.4468), underscoring why F1/Recall were prioritized.

## Hyperparameter Tuning (primary Gradient Boosting)

`RandomizedSearchCV` (`n_iter=20`, 5-fold stratified CV, `scoring='f1'`, training data only, balanced sample weights) completed in **32.30s** with **best CV F1 = 0.5388**: `n_estimators=150`, `learning_rate=0.08`, `max_depth=2`, `min_samples_split=5`, `min_samples_leaf=4`, `subsample=0.85`. Test Recall improved (0.5319 -> 0.5745), while test F1 and ROC-AUC dipped slightly relative to the untuned baseline.

## Top 10 Feature Importances (primary Gradient Boosting, saved output)

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | `MonthlyIncome` | 0.0976 |
| 2 | `Age` | 0.0739 |
| 3 | `DailyRate` | 0.0622 |
| 4 | `StockOptionLevel` | 0.0574 |
| 5 | `NumCompaniesWorked` | 0.0550 |
| 6 | `YearsWithCurrManager` | 0.0516 |
| 7 | `OverTime_Yes` | 0.0508 |
| 8 | `YearsAtCompany` | 0.0493 |
| 9 | `DistanceFromHome` | 0.0439 |
| 10 | `OverTime_No` | 0.0428 |

Importances measure impurity reduction within the model; they do not establish causation.

## Validation Note

The notebook uses a stratified 80:20 hold-out split, pipelines for leak-free encoding, and 5-fold CV only for tuning the primary model. All quoted metrics are from the saved notebook outputs. Key caveats: only 47 positive test cases (so a few predictions move Recall/F1 noticeably), no probability-threshold tuning, no repeated CV for final model selection, and no fairness audit. Before operational use, tune the decision threshold to retention budgets, validate with repeated stratified CV/SHAP, and audit for bias.

# Repository Contents

- `analysis.ipynb` - documented end-to-end notebook (EDA, preprocessing, 4 ensemble baselines, evaluation/visualizations, tuning, final selection) with saved outputs.
- `HR_Employee_Attrition.csv` - HR attrition dataset (1,470 rows x 35 columns). Note: the notebook's `DATA_PATH` expects `HR_Employee_Attrition (1).csv`; rename the local CSV or update that path when rerunning.
- `README.md` - project overview and summary of findings.

# Conclusion

Among the four ensembles, **AdaBoost** delivered the best attrition-focused performance (**F1 0.5000, Recall 0.7447, ROC-AUC 0.7978**) by catching 35 of 47 departures, while Random Forest's higher accuracy came at the cost of missed leavers. Tuning Gradient Boosting improved training CV F1 and test Recall but did not surpass AdaBoost on the hold-out test set.

The strongest signals are compensation, age/tenure, overtime, and manager stability - useful for proactive, supportive retention planning when treated as decision-support only. Next steps are threshold tuning, repeated CV, explainability, and fairness auditing before deployment.
