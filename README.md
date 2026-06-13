# Home Credit Default Risk

An end-to-end credit risk pipeline for the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) Kaggle competition: feature engineering across 7 relational tables, an ensemble of gradient-boosted models, and an interactive Streamlit app for exploration and risk scoring.

---

## Application Overview

![Overview](assets/overview.png)

## Data Exploration

![Data Exploration](assets/Data_Exploration.png)

## Model Performance

![Model Performance](assets/Model_Performance.png)

---

## Project structure

```
Home Credit Default Risk project/
├── Data/                          # https://huggingface.co/Mariam1095/home-credit-default-risk/tree/main/Data
│   ├── application_train.csv
│   ├── application_test.csv
│   ├── bureau.csv
│   ├── bureau_balance.csv
│   ├── previous_application.csv
│   ├── POS_CASH_balance.csv
│   ├── credit_card_balance.csv
│   └── installments_payments.csv
├── artifacts/                        # generated artifacts (see below)
├── App/
│   └── app.py
├── output/
│   └── submission.csv
├── Notebook/
│   └── Home Credit Default Risk.ipynb
└── requirements.txt
```

## Pipeline overview

The notebook follows the same structure for the main application table and each
supporting table (bureau, previous applications, installments, POS cash, credit
card):

1. **Data Understanding** — shape, dtypes, target relationship
2. **Data Quality Assessment** — missing values, anomalies, duplicates
3. **Data Cleaning** — anomaly handling, missing indicators, train-only
   median/mode imputation (no leakage)
4. **Exploratory Data Analysis** — distributions, target correlations
5. **Feature Engineering** — domain ratios (credit/income, payment rate,
   EXT_SOURCE combinations, delinquency flags, recency-weighted aggregates,
   etc.)
6. **Aggregation & Merge** — each table rolled up to one row per
   `SK_ID_CURR` and merged into `train` / `test`

After merging, the dataset goes through:

- **Label encoding** of categorical columns (fit on train+test combined,
  no target leakage)
- **Recency-weighted features** from installments / POS / credit card history
- **Feature selection** — a baseline LightGBM identifies zero-importance
  features, which are dropped to produce `train_fs` / `test_fs`

## Modeling

Three gradient-boosted models are trained with 5-fold `StratifiedKFold`
cross-validation on `train_fs`:

| Model    | Notes                                   |
|----------|-----------------------------------------|
| LightGBM | Optuna-tuned hyperparameters             |
| XGBoost  | Optuna-tuned hyperparameters             |
| CatBoost | Default depth-6 config with early stopping |

The three out-of-fold prediction sets are blended with weights optimized via
`scipy.optimize.minimize` (Nelder-Mead) to maximize OOF ROC-AUC.

| Model            | OOF AUC |
|------------------|---------|
| LightGBM         | 0.7941  |
| XGBoost          | 0.7943  |
| CatBoost         | 0.7920  |
| **Ensemble**     | **0.7953** |

A final single model per algorithm (`*_final.pkl`) is also trained on the
full training set with a held-out validation split, for use in the deployed
app.

## Artifacts (`artifacts/` folder)

| File | Description |
|---|---|
| `final_train.parquet`, `final_test.parquet` | Fully engineered datasets (before feature selection) |
| `train_fs.parquet`, `test_fs.parquet` | Feature-selected datasets used for modeling |
| `final_features.pkl` | List of model feature columns |
| `drop_cols.pkl` | Zero-importance columns dropped during feature selection |
| `categorical_columns.pkl` | Original categorical columns (label-encoded) |
| `feature_metadata.csv`, `feature_schema.csv` | Per-feature missing % and dtype |
| `aggregation_dicts.pkl` | Aggregation specs used per supporting table |
| `bureau_features.parquet`, `prev_features.parquet`, `inst_features.parquet`, `pos_features.parquet`, `cc_features.parquet` | Per-table aggregated features (intermediate) |
| `oof_lgb.pkl`, `oof_xgb.pkl`, `oof_cat.pkl` | Out-of-fold predictions per model |
| `test_preds_lgb.pkl`, `test_preds_xgb.pkl`, `test_preds_cat.pkl` | Test-set predictions per model |
| `best_ensemble_weights.pkl` | Optimized blend weights `[w_lgb, w_xgb, w_cat]` |
| `lgb_final.pkl`, `xgb_final.pkl`, `cat_final.pkl` | Final trained models (used by the app) |
| `shap_background.parquet` | Sample of training rows for SHAP |
| `submission.csv` | Kaggle submission file |

Only the bolded-equivalent subset (`final_train`, `final_test`, `train_fs`,
`test_fs`, `final_features.pkl`, `drop_cols.pkl`, `best_ensemble_weights.pkl`,
`oof_*.pkl`, `*_final.pkl`, `feature_metadata.csv`) is required to run the
app — the rest are pipeline/training artifacts.

## Running the app

```bash
cd App
pip install -r requirements.txt
streamlit run app.py
```

By default the app looks for artifacts in `../artifacts/`. To point elsewhere,
set the `ARTIFACTS_DIR` environment variable before running, or edit the path
constant at the top of `app.py`.

### App pages

| Page | Description |
|---|---|
| **Overview** | Dataset stats, OOF AUC per model and ensemble, target distribution |
| **Data Exploration** | Feature distributions by outcome, missing values, correlation with target |
| **Model Performance** | ROC curves, LightGBM feature importance, adjustable-threshold confusion matrix |
| **Applicant Risk Explorer** | Select a test-set applicant, view their risk score, per-model breakdown, and a SHAP explanation |
| **New Application** | Manual entry form for a new applicant's application-level details, with a quick risk estimate and SHAP explanation |

> **Note on "New Application":** most of the model's features come from
> bureau / previous-loan / repayment history, which a brand-new applicant
> doesn't have. The form fills those with population medians and only
> recomputes the directly affected features (EXT_SOURCE combinations,
> age/employment ratios, per-person amounts). Treat its output as a rough
> estimate — for existing applicants, use the **Applicant Risk Explorer**
> instead, which uses the full feature set.