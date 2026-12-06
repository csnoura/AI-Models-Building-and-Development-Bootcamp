# Customer Next-Month Spending — Regression

Predicting **how much each customer will spend next month**, using their order history and profile.

## Problem
On **30 September 2026**, an e-commerce company wants to estimate each customer's **net spend in October 2026**, to plan marketing, stock and customer care in advance.

- **Target:** `october_net_spend` (SAR), built from October orders
- **Target shape:** right-skewed (median 238 SAR, max 5,074 SAR), 50 of 420 customers spent nothing
- **Rule:** features use only data up to 2026-09-30. October data is used only to build the target.

## Dataset
| File | Rows | Content |
|---|---|---|
| `customer_profiles_challenge.csv` | 420 customers | City, loyalty tier, age, household size, income, preferred channel, support tickets, app sessions, marketing opt-in, signup date |
| `customer_transactions_challenge.csv` | 4,887 orders | June–October 2026: date, category, quantity, subtotal, discount, shipping, refund, status, payment method |

The data is messy on purpose: duplicates, three date formats, impossible values (age 145, negative prices), inconsistent labels and missing values.

## Approach
1. **EDA and data quality:** every issue documented with evidence, action and reason.
2. **Cleaning:** duplicates removed, dates parsed, labels cleaned, extreme prices dropped.
3. **Net order spend:** `max(subtotal − discount, 0) + shipping − refund`, clipped at 0; cancelled orders = 0. Supported by the data: refunds match the items paid, not the shipping.
4. **Feature engineering (June–September only):** `num_orders`, `total_net_spend`, `recency_days`, `median_order_value`, `return_rate`, `category_diversity`, `spend_last_30d`, `monthly_trend`, plus profile features (26 columns after one-hot encoding).
5. **Leakage check:** every feature audited; missing values and scaling fitted on the train set only.
6. **Modeling:** 6 models, same split (80/20, `random_state=42`), hyperparameters tuned with 5-fold cross-validation on the train set (MAE).
7. **Evaluation:** test set used once per model; cross-validation MAE as a stability check.

## Models and Preprocessing
| Model | Preprocessing | Tuned hyperparameters |
|---|---|---|
| Linear Regression (baseline) | — | — |
| KNN | StandardScaler | `n_neighbors`, `weights`, `metric` |
| Decision Tree | — | `max_depth`, `min_samples_leaf` |
| Random Forest | — | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| Gradient Boosting | — | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `loss` |
| SVR | StandardScaler | `kernel`, `C`, `epsilon`, `gamma` |

All models use the same features, so differences come from the model. Each model only gets the preprocessing it needs.

## Results (test set, 84 customers)
| Model | MAE (SAR) | RMSE (SAR) | R² | CV MAE (train) |
|---|---|---|---|---|
| **SVR** | **174.08** | **241.24** | **0.482** | **240.58** |
| Gradient Boosting | 179.77 | 245.58 | 0.463 | 247.51 |
| Linear Regression | 192.37 | 254.74 | 0.422 | 273.45 |
| Random Forest | 195.12 | 258.41 | 0.405 | 254.35 |
| KNN | 205.62 | 277.19 | 0.315 | 262.18 |
| Decision Tree | 216.73 | 287.87 | 0.262 | 253.36 |

**Main metric: MAE** — the average error in riyals, easy to explain, and less affected by the few very large spenders than RMSE.

## Best Model: SVR
- Best on every test metric and in cross-validation, so the result is stable.
- 18 SAR better MAE than the Linear Regression baseline.
- It chose a **straight line** (`linear` kernel, `epsilon` = 100, `C` = 10), the same shape as Linear Regression. The gain comes from how it measures errors: errors under 100 SAR are ignored and larger errors are not squared, so a few very large spenders cannot pull the line away from most customers.

## Key Findings
- The relationship is mostly linear: the best model is a straight line, and the flexible tree models did not gain from their flexibility.
- The two best models both reduce the effect of very large spenders: SVR (tube + no squaring) and Gradient Boosting (`loss = absolute_error`).
- The strongest signals: past spend (`total_net_spend`, `median_order_value`, `spend_last_30d`), app activity (`app_sessions_30d`) and the spending trend (`monthly_trend`).
- A single Decision Tree (depth 3) can only predict 8 values, so it is the weakest on test.
- Very large spenders are still under-predicted by every model, and R² ≈ 0.48 means half of the variation in October spend is not explained by the history.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Customer_Spending_Regression.ipynb
```
The two CSV files are in the shared `../data/` folder. The full run takes about 5 minutes.

## Repository Structure
```
Supervised-Learning/
├── data/
│   ├── customer_profiles_challenge.csv
│   └── customer_transactions_challenge.csv
└── Customer-Spending-Regression/
    ├── Customer_Spending_Regression.ipynb   # Full project: EDA, cleaning, features, 6 models, comparison
    ├── requirements.txt
    └── README.md
```
