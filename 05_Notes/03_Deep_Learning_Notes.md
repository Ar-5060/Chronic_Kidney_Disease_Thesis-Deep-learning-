# 03 · Deep Learning Models – Notes
Notebook: `02_Code/03_Deep_Learning_Models.ipynb`

## Models
- **MLP**: scikit-learn, 64-32, early stopping.
- **DNN**: PyTorch, 128-64-32, BatchNorm + ReLU + Dropout 0.3, Adam (lr 1e-3, wd 1e-4), weighted BCE (pos_weight = neg/pos), early stopping (patience 20) on 15% of training data.
- **TabNet**: n_d = n_a = 16, 4 steps, balanced sampling, early stopping on AUC.

## Results (NHANES)
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| MLP | 0.796 ± 0.023 | 0.813 | 0.583 |
| **DNN** | **0.812 ± 0.013** | **0.815** | **0.591** |
| TabNet | 0.785 ± 0.015 | 0.804 | 0.576 |

## Interpretation (RQ2, RQ3)
- DNN is the best model overall, but its lead over Random Forest (+0.003 CV AUC) is far smaller than the CV standard deviation (≈0.015). Honest conclusion: **DL matches but does not clearly beat ML on this tabular data** — consistent with the literature (Grinsztajn et al., 2022).
- TabNet is weakest on NHANES: TabNet usually needs more data than ~6,500 training rows.
- Advantage of the DNN for the framework: smooth probabilities, works with SHAP/LIME, easy to extend.
