# 08 · Final Summary & Next Steps

## One-paragraph summary (for abstract)
Using 8,114 NHANES adults and a leakage-free design (creatinine, eGFR, albumin and ACR excluded from inputs), a deep neural network
predicted CKD risk (eGFR < 60 or ACR ≥ 30) with ROC-AUC 0.815 on held-out data, comparable to Random Forest and XGBoost (0.81).
At 80% sensitivity, specificity was ~0.64. Without any laboratory test the DNN kept ROC-AUC ≈ 0.78. SHAP identified age, BUN,
hypertension, blood pressure and uric acid as the main drivers. Models trained on UCI reached near-perfect accuracy but dropped to
ROC-AUC 0.67–0.75 on NHANES, showing that benchmark performance overstates real-world screening ability.

## Possible improvements (if time allows)
1. Hyper-parameter search for DNN/XGBoost (Optuna, nested inside CV).
2. Repeat CV with 5 different seeds → more stable comparisons; DeLong test for ROC-AUC differences.
3. Survey-weighted evaluation (sample weights in metrics) as a sensitivity analysis.
4. Separate models for eGFR < 60 and ACR ≥ 30.
5. A simple Streamlit demo of the screening tool for the defence.

## Limitations to state
Single visit (no 3-month confirmation) · self-reported diabetes/hypertension · cross-sectional data · different label definitions across datasets · UCI is small.
