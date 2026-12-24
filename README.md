# Waze User Churn Prediction — EDA & Ensemble Modeling

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mqt5Iff8-YDWlbJfMoukuaIdQgeIxHDG?ouid=103164083284769835360)

![Project Title Card](screenshots/01_title_card.png)

## Overview
A comprehensive business data science notebook predicting **user churn vs. retention** across **14,999 Waze app users** (`waze.csv`, 13 features). Combines deep visual EDA (**52 diagnostic plots**), distribution transformations, class-imbalance handling (`SMOTE`), and tuned tree ensembles.

## Pipeline Stages
1. **Stage 1 — Setup & Data Loading:** Loads `waze.csv` (`14,999 × 13`) and inspects schema and missing values.
2. **Stage 2 — Cleaning & Label Encoding:** Imputes missing target labels via mode, inspects feature cardinality, and encodes categorical fields with `LabelEncoder`.
3. **Stage 3 — Visual EDA & Skewness Diagnostics:** Plots raw distributions across all numeric features to identify heavy right-skew and outliers.
4. **Stage 4 — Distribution Transformations:** Compares `PowerTransformer` and `QuantileTransformer` effects visually before modeling.
5. **Stage 5 — Resampling & Ensemble Modeling:** Handles class imbalance with `SMOTE`, tunes `RandomForestClassifier` with `GridSearchCV`, and trains `AdaBoostClassifier` and `XGBClassifier`.
6. **Stage 6 — Unified Evaluation:** Compares accuracy, precision, recall, and F1 across all three ensembles on a `3,000`-row holdout set.

## Key Verified Results (`n = 3,000` Holdout)

| Model | Accuracy | Key Trade-Off |
| --- | --- | --- |
| **XGBoost Classifier** | **`80.00%`** | Best overall accuracy |
| Random Forest (`GridSearchCV`) | `78.43%` | Strong majority retention F1 (`0.87`) |
| AdaBoost Classifier | `68.93%` | Highest minority churn recall (**`0.67`** vs `0.33`) |

![Waze Ensemble Comparison](screenshots/02_results_visual.png)

## Repository Structure
```
05-waze-churn-xgboost/
├── waze_user_churn_prediction.ipynb   # Cleaned, staged Colab notebook
├── README.md
├── requirements.txt
├── FREELANCE_DESCRIPTION.md
└── screenshots/
    ├── 01_title_card.png
    └── 02_results_visual.png
```
