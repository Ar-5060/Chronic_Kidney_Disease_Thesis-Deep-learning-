# 07 · Cross-Dataset Generalization – Notes
Notebook: `02_Code/07_Cross_Dataset_Evaluation.ipynb`

## Method
12 common features (age, dbp, glucose, blood urea, sodium, potassium, hemoglobin, hematocrit, WBC, RBC, hypertension, diabetes).
NHANES BUN → urea (× 2.14). Same test sets for within vs cross.

## Results (test ROC-AUC)
| Model | UCI→UCI | NHANES→UCI | NHANES→NHANES | UCI→NHANES |
|---|---|---|---|---|
| LR | 0.973 | 0.856 | 0.788 | 0.698 |
| RF | 0.994 | 0.845 | 0.798 | 0.708 |
| XGBoost | 0.992 | 0.894 | 0.797 | 0.693 |
| MLP | 0.982 | 0.869 | 0.797 | 0.753 |
| DNN | 0.977 | 0.886 | 0.798 | 0.712 |
| TabNet | 0.928 | 0.889 | 0.797 | 0.671 |

## Interpretation (RQ5)
- **UCI → NHANES drops by ≈ 0.05–0.13**: a model trained on a small hospital dataset of advanced CKD does not transfer to early-stage population screening.
- **NHANES → UCI still works well (0.85–0.89)**: a population-trained model can recognise advanced CKD. Generalization is **asymmetric**.
- Large distribution shift (figure `07_feature_shift_smd.png`): UCI has much higher blood urea and lower hemoglobin.
- Message: benchmark accuracy on UCI (~99–100%) is not evidence of real-world screening ability.
