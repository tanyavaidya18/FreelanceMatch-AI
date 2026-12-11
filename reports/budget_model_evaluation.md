# Budget prediction - model evaluation (Phase 23A)

Generated 2026-12-09 12:22 UTC from `upwork-jobs.csv` (53058 rows). All numbers below were computed by `ml/train_budget_model.py` on a held-out 20 % test split (seed 42). Amounts are **USD** (fixed price) and **USD per hour** (hourly); the two are never mixed.

## Fixed (USD)

Rows used: 21655 of 21873 (excluded 0 below the minimum of 5.0 and 218 above the 99.0th percentile cap of 9000.0). Split: train 13859 / validation 3465 / test 4331.

| Model | Val RMSE (log) | Test MAE (USD) | Test RMSE (USD) | Test R² (USD) | Test MAE (log) | Test R² (log) |
|---|---|---|---|---|---|---|
| Baseline: training median (100.0) | - | 306.433 | 808.912 | -0.0947 | 1.3125 | -0.0048 |
| ridge (fit on train only) | 1.3632 | 273.779 | 747.25 | 0.0659 | 1.0475 | 0.3078 |
| random_forest (fit on train only) | 1.3925 | 272.259 | 751.199 | 0.056 | 1.07 | 0.2758 |
| gradient_boosting (fit on train only) | 1.4006 | 275.642 | 749.252 | 0.0608 | 1.0812 | 0.2726 |

**Selected: ridge** (lowest validation RMSE on log1p(target)), refit on train+validation. Final test metrics: MAE 271.711, RMSE 742.321, R² 0.0781 (USD scale); MAE 1.0343, R² 0.3239 (log scale). Beats the median baseline on MAE: **yes**.

Prediction range: empirical 10th-90th percentile of test residuals in log space (multiplicative); empirical coverage on test = 0.8 (nominal 0.8).

## Hourly (USD/hour)

Rows used: 22728 of 22956 (excluded 0 below the minimum of 3.0 and 228 above the 99.0th percentile cap of 130.0). Split: train 14545 / validation 3637 / test 4546.

| Model | Val RMSE (log) | Test MAE (USD) | Test RMSE (USD) | Test R² (USD) | Test MAE (log) | Test R² (log) |
|---|---|---|---|---|---|---|
| Baseline: training median (22.5) | - | 14.026 | 20.98 | -0.042 | 0.5649 | -0.0128 |
| ridge (fit on train only) | 0.5671 | 11.228 | 17.285 | 0.2927 | 0.4399 | 0.3725 |
| random_forest (fit on train only) | 0.5758 | 11.321 | 17.636 | 0.2636 | 0.4445 | 0.3438 |
| gradient_boosting (fit on train only) | 0.5753 | 11.488 | 17.687 | 0.2593 | 0.4526 | 0.34 |

**Selected: ridge** (lowest validation RMSE on log1p(target)), refit on train+validation. Final test metrics: MAE 11.156, RMSE 17.162, R² 0.3027 (USD scale); MAE 0.4374, R² 0.3793 (log scale). Beats the median baseline on MAE: **yes**.

Prediction range: empirical 10th-90th percentile of test residuals in log space (multiplicative); empirical coverage on test = 0.8 (nominal 0.8).

## Plain verdict

* fixed: R² 0.0781 on the USD scale and 0.3239 on the log scale -> LOW explanatory power; it beats the median baseline but most of the variation in budgets is not explained.
* hourly: R² 0.3027 on the USD scale and 0.3793 on the log scale -> LOW explanatory power; it beats the median baseline but most of the variation in budgets is not explained.

## How to read this

* R² on the USD scale is dominated by a few large budgets; the log-scale numbers describe typical (relative) error better.
* A low R² means the text/category/country features explain only part of what clients decide to pay. Treat estimates as a rough market reference, not a quote.
* Descriptions were stripped of the price trailer and every money amount before featurizing (target-leakage control, covered by `tests/test_budget.py`).
