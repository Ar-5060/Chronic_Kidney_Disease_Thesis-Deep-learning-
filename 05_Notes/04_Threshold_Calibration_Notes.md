# 04 · Threshold Tuning & Calibration – Notes
Notebook: `02_Code/04_Threshold_Tuning_Calibration.ipynb`

## Method
Thresholds chosen on out-of-fold predictions of the training set (no test leakage):
0.5, Youden J, and "recall ≥ 0.80" (screening target, set in the config).

## Results (NHANES test, recall ≥ 0.80 rule)
| Model | Recall | Specificity | F1 |
|---|---|---|---|
| Logistic Regression | 0.782 | 0.646 | 0.463 |
| Random Forest | 0.810 | 0.638 | 0.470 |
| XGBoost | 0.813 | 0.610 | 0.455 |
| MLP | 0.810 | 0.650 | 0.477 |
| DNN | 0.806 | 0.636 | 0.467 |
| TabNet | 0.833 | 0.591 | 0.452 |

## Calibration (Brier, lower = better; "always predict prevalence" = 0.148)
| Model | Raw | Isotonic |
|---|---|---|
| LR | 0.172 | 0.112 |
| RF | 0.127 | 0.112 |
| XGBoost | 0.146 | 0.110 |
| MLP | 0.110 | 0.111 |
| DNN | 0.164 | **0.109** |
| TabNet | 0.177 | 0.111 |

## Interpretation
- Catching ~80% of at-risk people costs ~36% false positives → acceptable for a cheap first-step screen followed by a urine/creatinine test.
- Class weighting makes raw probabilities too high (raw Brier worse than the trivial baseline for LR/DNN/TabNet). Isotonic recalibration fixes it → always report calibrated probabilities if the model outputs a "risk %".
