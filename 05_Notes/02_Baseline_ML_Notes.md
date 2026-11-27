# 02 · Traditional ML Baselines – Notes
Notebook: `02_Code/02_Baseline_ML_Models.ipynb`

## Setup
LR (class_weight balanced), Random Forest (300 trees, balanced), XGBoost (300 trees, depth 4, scale_pos_weight).
Pipeline = median imputation → standard scaling (→ one-hot race) → model. 5-fold CV on train, one test evaluation.

## Results (NHANES, threshold 0.5)
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.799 ± 0.015 | 0.800 | 0.570 |
| Random Forest | 0.808 ± 0.016 | 0.807 | 0.566 |
| XGBoost | 0.805 ± 0.019 | 0.811 | 0.588 |

UCI benchmark: all three reach ROC-AUC ≈ 1.00.

## Interpretation
- Simple LR is already close to the tree models → the signal is mostly monotonic (age, BUN, BP...).
- PR-AUC ≈ 0.57–0.59 vs prevalence 0.18 → about 3× better than random.
