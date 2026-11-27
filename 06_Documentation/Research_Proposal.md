# Research Proposal

## Title
An Explainable Deep Learning-Based Framework for Early Chronic Kidney Disease (CKD) Risk Screening Using Clinical Data

**Department:** Software Engineering · **Domain:** Artificial Intelligence & Deep Learning · **Data:** numerical/tabular clinical data

## 1. Background
Chronic Kidney Disease often progresses without clear symptoms in its early stages. Routine clinical measurements
(age, blood pressure, blood tests, diabetes and hypertension history) may reveal people at risk before kidney damage is advanced.
This research builds an explainable deep learning framework that screens for CKD risk from such tabular data.

## 2. Aim
To develop an explainable deep learning-based framework for early CKD risk screening using numerical clinical data and to
evaluate its predictive performance, interpretability, calibration and generalization across datasets.

## 3. Objectives
1. Collect and analyse CKD-related clinical datasets from UCI and NHANES 2017–March 2020.
2. Identify clinical features associated with kidney function abnormalities.
3. Develop traditional ML (LR, RF, XGBoost) and deep learning (MLP, DNN, TabNet) models.
4. Compare models with appropriate metrics, threshold tuning and calibration.
5. Apply SHAP and LIME to explain model predictions.
6. Evaluate generalization across datasets (UCI ↔ NHANES).

## 4. Research Questions
| ID | Question |
|---|---|
| RQ1 | Which clinical features are most relevant for CKD risk screening? |
| RQ2 | How effectively can deep learning models identify potential CKD risk? |
| RQ3 | How does deep learning perform compared with traditional ML? |
| RQ4 | How can SHAP and LIME explain model predictions? |
| RQ5 | How well does the model generalize across different clinical datasets? |

## 5. Datasets
| | UCI CKD | NHANES 2017–March 2020 |
|---|---|---|
| Role | benchmark classification | population screening + independent validation |
| Size | 400 patients, 24 features | 8,114 labelled adults (18+) |
| Label | clinical CKD diagnosis | eGFR < 60 or ACR ≥ 30 mg/g |
| Files | 1 CSV | P_DEMO, P_ALB_CR, P_BIOPRO, P_BPXO, P_BMX, P_DIQ, P_BPQ, P_CBC |

The datasets are analysed separately and never merged.

## 6. Novelty / Contributions
1. **Leakage-free early screening**: NHANES label built from eGFR/ACR, while creatinine, eGFR, albumin and ACR are excluded from inputs.
2. Fair, identical-protocol comparison of 3 ML and 3 DL models.
3. Clinically motivated ablation (BUN removed; no-lab model).
4. Calibration analysis and screening thresholds, not only accuracy.
5. SHAP + LIME explanations with an agreement check.
6. Two-way cross-dataset evaluation showing the gap between benchmark and population performance.

## 7. Timeline (16 weeks)
| Phase | Weeks |
|---|---|
| Literature review | 1–3 |
| Dataset collection | 4–5 |
| Preprocessing | 6–7 |
| Model development | 8–10 |
| Evaluation & explainability | 11–12 |
| Results analysis | 13 |
| Thesis writing | 14–16 |

## 8. Key references to cite
- KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of CKD.
- Inker et al. (2021), New creatinine- and cystatin C-based equations to estimate GFR without race, *NEJM*.
- Rubini et al. (2015), UCI Chronic Kidney Disease dataset.
- CDC/NCHS, NHANES 2017–March 2020 Pre-pandemic data documentation.
- Lundberg & Lee (2017), SHAP, *NeurIPS*. · Ribeiro et al. (2016), LIME, *KDD*.
- Arik & Pfister (2021), TabNet, *AAAI*. · Chen & Guestrin (2016), XGBoost, *KDD*.
- Grinsztajn et al. (2022), Why do tree-based models still outperform deep learning on tabular data?, *NeurIPS*.
