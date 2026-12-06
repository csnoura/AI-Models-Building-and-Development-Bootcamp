# Customer Next-Month Spending — Classification

Predicting which customers will become **high spenders next month**, using their order history and profile.

## Problem
On **30 September 2026**, an e-commerce company wants to know which customers will spend **250 SAR or more in October**, so it can plan marketing and customer care in advance.

- **Target:** `high_spender_next_month` = 1 if October net spend ≥ 250 SAR, else 0
- **Classes:** 203 high spenders (48.3%) and 217 others (51.7%), almost balanced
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
3. **Net order spend:** `max(subtotal − discount, 0) + shipping − refund`, clipped at 0; cancelled orders = 0.
4. **Feature engineering (June–September only):** `num_orders`, `total_net_spend`, `recency_days`, `median_order_value`, `return_rate`, `category_diversity`, `spend_last_30d`, `monthly_trend`, plus profile features (26 columns after one-hot encoding).
5. **Leakage check:** every feature audited; October spend removed from X; missing values, scaling and transformations fitted on the train set only.
6. **Modeling:** 7 models, same split (80/20, stratified, `random_state=42`), hyperparameters tuned with 5-fold cross-validation on the train set (F1).
7. **Evaluation:** test set used once per model, at threshold 0.5 and at a threshold tuned on the train set.

## Models and Preprocessing
| Model | Preprocessing | Tuned hyperparameters |
|---|---|---|
| KNN | StandardScaler | `n_neighbors`, `weights`, `metric` |
| Decision Tree | — | `max_depth`, `min_samples_leaf`, `criterion` |
| Random Forest | — | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| Gradient Boosting | — | `n_estimators`, `learning_rate`, `max_depth`, `subsample` |
| SVC | StandardScaler | `kernel`, `C`, `gamma` |
| Logistic Regression | StandardScaler | `C` |
| Naive Bayes (Gaussian + Bernoulli) | PowerTransformer (numeric) | `var_smoothing`, `alpha` |

All models use the same features, so differences come from the model. Each model only gets the preprocessing it needs.

## Results (test set, 84 customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | F1 at tuned threshold | CV ROC-AUC (train) |
|---|---|---|---|---|---|---|---|
| **SVC** | **0.750** | 0.750 | **0.732** | **0.741** | 0.802 | 0.742 | 0.756 |
| Random Forest | **0.750** | **0.778** | 0.683 | 0.727 | 0.794 | 0.702 | 0.739 |
| Logistic Regression | 0.726 | 0.737 | 0.683 | 0.709 | **0.808** | **0.755** | 0.749 |
| Decision Tree | 0.714 | 0.707 | 0.707 | 0.707 | 0.764 | 0.685 | 0.692 |
| Gradient Boosting | 0.690 | 0.714 | 0.610 | 0.658 | 0.801 | 0.753 | 0.709 |
| Naive Bayes | 0.690 | 0.727 | 0.585 | 0.649 | 0.766 | 0.700 | **0.761** |
| KNN | 0.690 | 0.742 | 0.561 | 0.639 | 0.749 | 0.706 | 0.714 |

Metrics at threshold 0.5 unless noted.

## Best Model: SVC
- Highest F1 at the default threshold (0.741), with balanced Precision and Recall.
- Stable: near the top on the test set and in cross-validation.
- It chose a smooth boundary (`rbf`, `gamma` = 0.01, `C` = 1). The relationship is mostly simple (more past spend and activity → more likely high spender), and the data is small, so a smooth, regularized model works best.

## Key Findings
- The top models (SVC, Logistic Regression, Gradient Boosting) are very close; with 84 test customers, differences of about 0.01 are within noise.
- Gradient Boosting looked strong on the test set but was weak in cross-validation, so its test score is likely luck.
- The strongest signals in every tree model: `total_net_spend`, `median_order_value`, `spend_last_30d` and `app_sessions_30d`.
- Customers whose behavior changes in October look like normal customers in their history, so every model misses some of them.
- Lowering the threshold catches more high spenders (higher Recall) at the cost of more false alarms; useful when missing a high spender costs more.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Customer_Spending_Classification.ipynb
```
The two CSV files are in the shared `../data/` folder. The full run takes about 3 minutes.

## Repository Structure
```
Supervised-Learning/
├── data/
│   ├── customer_profiles_challenge.csv
│   └── customer_transactions_challenge.csv
└── Customer-Spending-Classification/
    ├── Customer_Spending_Classification.ipynb   # Full project: EDA, cleaning, features, 7 models, comparison
    ├── requirements.txt
    └── README.md
```
