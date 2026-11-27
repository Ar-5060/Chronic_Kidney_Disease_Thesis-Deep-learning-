# 06 · Explainable AI (SHAP & LIME) – Notes
Notebook: `02_Code/06_Explainability_SHAP_LIME.ipynb`

## Method
- SHAP permutation explainer on original features (same method for XGBoost and DNN), 300 test patients, 100 background rows.
- LIME on 3 DNN cases: true positive, false negative, true negative.

## Results
- **Top features:** XGBoost → age, BUN, uric acid, hypertension, glucose; DNN → age, BUN, hypertension, sex, diabetes, systolic BP. Age and BUN are #1 and #2 in both (rank agreement: Spearman value printed in the notebook).
- Directions are clinically sensible: older age, higher BUN, higher uric acid, hypertension, diabetes, high glucose and lower hemoglobin raise risk.
- UCI (XGBoost): hemoglobin, specific gravity, serum creatinine, albumin dominate → typical of advanced CKD.
- SHAP vs LIME share 2–3 of their top-5 features for each case → partial agreement; LIME is less stable (random sampling), which is a known limitation.

## What to write (RQ1, RQ4)
- RQ1 answer = the SHAP ranking table `04_Results/tables/06_shap_global_importance_nhanes.csv`.
- The false-negative case (SEQN 109903) shows *why* the model misses: a 53-year-old man with hypertension (SBP 151) but normal eGFR (79), no diabetes and normal glucose. His only abnormality is albuminuria (ACR 256 mg/g), which the inputs cannot see. Point for discussion: models without a urine test will miss albuminuria-only cases, so a positive screen should lead to an ACR test.
