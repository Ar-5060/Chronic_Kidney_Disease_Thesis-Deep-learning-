# 05 · Feature Ablation – Notes
Notebook: `02_Code/05_Feature_Ablation_BUN.ipynb`

## Why
BUN is filtered by the kidney → a reviewer may say the model just "reads kidney function". We remove it, and also test a **no-lab** version (questionnaire + exam only).

## Results (CV ROC-AUC)
| Model | Full (21) | No BUN (20) | No lab tests (11) |
|---|---|---|---|
| LR | 0.799 | 0.790 | 0.771 |
| RF | 0.808 | 0.796 | 0.768 |
| XGBoost | 0.805 | 0.794 | 0.767 |
| MLP | 0.796 | 0.790 | 0.752 |
| DNN | 0.812 | 0.803 | 0.777 |
| TabNet | 0.785 | 0.770 | 0.757 |

## Interpretation
- Removing BUN costs only ≈ 0.01 AUC → the model is **not** dependent on a kidney marker.
- With **no blood/urine test at all**, the DNN still reaches ≈ 0.78 → a strong argument for low-cost early screening (main practical contribution).
