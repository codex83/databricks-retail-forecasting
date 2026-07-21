# Databricks Retail Forecasting

**125M+ transactions** · **54 stores** · **4,100 products** · **16-day forecast horizon** · **Live A/B tested endpoint**

---

## Overview

Corporación Favorita is one of Ecuador's largest grocery chains. This project builds a complete MLOps pipeline — from raw data ingestion to a deployed REST endpoint — to forecast daily unit sales at the store-product level.

![Sales Trend](graphs/Overall%20sales%20trend%20over%20time.png)
*5 years of daily sales data across 54 stores — 125M+ transactions*

---

## Pipeline

```
Raw CSV Files (Unity Catalog Volume)
         │
         ▼
   Bronze Layer    ──  Raw ingestion, no transformation
         │
         ▼
   Silver Layer    ──  Cleaned, joined (stores · items · oil · holidays)
         │
         ▼
    Gold Layer     ──  Lag features · Rolling statistics · Model-ready
         │
         ▼
  Model Training   ──  LightGBM (champion) vs XGBoost (challenger)
         │
         ▼
MLflow Registry    ──  Versioned models · Champion/challenger aliases
         │
         ▼
Model Serving      ──  Live REST endpoint · 80/20 A/B traffic split
         │
         ▼
  Kaggle Submit    ──  3.37M predictions · Public score: 0.75292
```

---

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_setup` | Unity Catalog, Volume creation, file ingestion |
| 02 | `02_bronze_tables` | Raw CSV → Delta bronze tables |
| 03 | `03_silver_tables` | Cleaning, joins, oil forward-fill, locale-aware holiday join |
| 04 | `04_gold_tables` | Lag features, rolling statistics via PySpark window functions |
| 05 | `05_eda` | Exploratory data analysis |
| 06a | `06a_model_a_lightgbm_2017` | Champion training + MLflow logging + pyfunc wrapper |
| 06b | `06b_model_b_xgboost_2017` | Challenger training + MLflow logging |
| 07 | `07_model_comparison` | Head-to-head RMSE comparison |
| 08 | `08_mlflow_registry` | Model registration and aliasing |
| 09 | `09_ab_testing` | Live A/B test via serving endpoint |
| 10 | `10_inference` | Test set predictions, Kaggle submission |

---

## Dataset

Source: [Corporación Favorita Grocery Sales Forecasting — Kaggle](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting)

| File | Rows | Description |
|---|---|---|
| `train.csv` | 125.5M | Daily unit sales per store-product pair (2013–2017) |
| `test.csv` | 3.37M | Store-product pairs to forecast (Aug 16–31, 2017) |
| `stores.csv` | 54 | Store metadata — city, state, type, cluster |
| `items.csv` | 4,100 | Product metadata — family, class, perishable flag |
| `oil.csv` | 1,218 | Daily oil prices (Ecuador is an oil-dependent economy) |
| `holidays_events.csv` | 350 | National, regional, and local holidays with transfer flags |
| `transactions.csv` | 83,488 | Daily store transaction counts |
| `sample_submission.csv` | 3.37M | Submission format template |

All files are ingested into a Unity Catalog Volume (`workspace.default.favorita_raw`) and loaded into Delta bronze tables via Spark.

---

## Data Engineering

### Medallion Architecture

**Bronze** — Raw files ingested as-is into Delta tables. No transformation, full source fidelity.

**Silver** — Cleaned and enriched:
- Stores, items, oil prices, and holidays joined to every transaction
- Oil price forward-filled (carry last known price forward), backward-filled for earliest dates
- Holiday join is locale-aware: National holidays apply to all stores, Regional matches store state, Local matches store city
- Negative unit sales clipped to 0

**Gold** — Feature engineering via PySpark window functions partitioned by `store_nbr` × `item_nbr`:

| Feature | Description |
|---|---|
| `lag_1 / 3 / 5 / 7 / 14 / 30 / 60 / 140` | Unit sales N days prior |
| `rolling_avg_7 / 14 / 30` | Rolling mean over N-day window |
| `rolling_std_7 / 30` | Rolling standard deviation over N-day window |

---

## Exploratory Data Analysis

### Sales by Product Family

![Sales by Family](graphs/Sales%20by%20product%20family.png)

Poultry, Produce, and Beverages are the highest-volume categories. This informed feature engineering — `family` and `item_nbr` are strong predictors.

### Weekly Seasonality

![Sales by Day of Week](graphs/Sales%20by%20day%20of%20week.png)

Clear weekend uplift pattern — Sunday and Monday peak, mid-week dip. `day_of_week` captured as a feature.

### Holiday & Promotion Effects

<table>
<tr>
<td><img src="graphs/Holiday%20effect%20on%20sales.png"/></td>
<td><img src="graphs/Promotion%20effect%20on%20sales.png"/></td>
</tr>
</table>

Holidays drive ~14% higher average sales. Promotions show a meaningful uplift and are included as a binary feature.

### Oil Price Effect

![Oil Price Effect](graphs/Oil%20price%20effect%20on%20sales.png)

Sales peak when oil prices are in the $55–70 range and fall off at extremes — reflecting Ecuador's oil-dependent economy.

### Key Finding — Outlier Analysis

> **0.47% of rows have unit_sales > 100, but they drive RMSE from 7.22 to 195.23.**

| Segment | RMSE |
|---|---|
| Sales ≤ 100 | 7.22 |
| Sales > 100 | 195.23 |

This was the insight behind using a **log1p target transform** — compressing the scale so extreme values don't dominate the loss.

---

## Modelling

All models trained on 2017 data only (23.8M rows filtered from 125M) with a temporal split:
- **Train:** 2017-01-01 → 2017-07-30
- **Validation:** 2017-07-31 → 2017-08-15 
- **Target:** `log1p(unit_sales)` — reversed with `expm1` at inference

### Champion — LightGBM

```python
params = {
    "num_leaves": 128,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "min_child_samples": 50,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "num_boost_round": 3000
}
```

### Challenger — XGBoost

```python
params = {
    "max_depth": 7,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "tree_method": "hist",
    "num_boost_round": 3000
}
```

### Results

| Model | Validation Log RMSE | Result |
|---|---|---|
| LightGBM (Champion) | 0.4824 | ✅ Selected |
| XGBoost (Challenger) | 0.4826 | |

### Feature Importance

| Feature | Importance | Insight |
|---|---|---|
| `rolling_avg_7` | 3.57e+10 | Recent sales history is the strongest signal |
| `rolling_avg_30` | 4.38e+09 | Longer-term trend also matters |
| `lag_14` | 2.63e+09 | Two-week prior sales |
| `lag_7` | 2.33e+09 | One-week prior sales |
| `oil_price` | 1.79e+09 | Ecuador's oil-linked economy |
| `transactions` | 1.58e+09 | Store foot traffic |
| `item_nbr` | 1.47e+09 | Product-level demand variation |

---

## MLflow & Model Registry

Every training run is tracked with MLflow — parameters, metrics, and model artifacts logged per experiment.

| Version | Model | Alias | Note |
|---|---|---|---|
| v1 | LightGBM | — | Original training run |
| v2 | XGBoost | `challenger` | 80% sample (serverless memory constraint) |
| v3 | LightGBM pyfunc | `champion` | With categorical encoding wrapper |

**Why a pyfunc wrapper?**

LightGBM uses pandas categorical dtype for `city`, `state`, `family`, and `type` during training. REST endpoints receive JSON which has no dtype concept — columns arrive as plain strings, causing a schema mismatch at inference time. The pyfunc wrapper handles categorical encoding internally, making the endpoint self-contained regardless of input format.

---

## Model Serving & A/B Testing

A live REST endpoint was deployed on Databricks Model Serving with an 80/20 traffic split:

```
POST /serving-endpoints/favorita-sales-forecast/invocations
  ├── 80% → Champion (LightGBM pyfunc v3)
  └── 20% → Challenger (XGBoost v2)
```

100 real records from the gold table were routed through the endpoint:

| Model | N | Mean Prediction | Std |
|---|---|---|---|
| Champion (LightGBM) | 100 | 1.2229 | 0.1503 |
| Challenger (XGBoost) | 100 | 1.2218 | 0.1535 |

Both models produce near-identical predictions — confirming consistent behaviour in production. Champion retained.

---

## Kaggle Results

Predictions generated for **3,370,464 test records** (2017-08-16 to 2017-08-31) using the champion model. Inference uses a lookback window approach — the last 140 days of training data are stacked with test records so window functions compute correct lag values for each test date.

| Leaderboard | Score |
|---|---|
| Public | **0.75292** |
| Private | 0.80941 |

Baseline result without hyperparameter tuning. Next step: Hyperopt with Databricks distributed tuning across `num_leaves`, `learning_rate`, and `min_child_samples`.

---

## Stack

| Layer | Tools |
|---|---|
| Platform | Databricks (serverless compute) |
| Storage | Delta Lake, Unity Catalog |
| Processing | Apache Spark, PySpark |
| ML | LightGBM, XGBoost |
| Experiment Tracking | MLflow |
| Deployment | Databricks Model Serving, MLflow Model Registry |
| Language | Python, PySpark |

---

## Reproducing This Project

1. Create a Databricks workspace (Free Edition or above)
2. Create a Unity Catalog Volume: `workspace.default.favorita_raw`
3. Upload the Kaggle dataset files to the Volume
4. Run notebooks in order: `01` through `10`

Dataset: [Corporación Favorita Grocery Sales Forecasting — Kaggle](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting)
