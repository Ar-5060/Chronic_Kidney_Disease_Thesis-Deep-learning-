# Methodology (Chapter 3 draft)

## 3.1 Overall framework
Raw data → cleaning → feature engineering (eGFR, ACR) → label → fixed train/test split → leakage-free pipelines
→ 6 models → CV + test evaluation → threshold tuning & calibration → ablation → SHAP/LIME → cross-dataset evaluation.

## 3.2 Preprocessing
- **Missing values:** median imputation (numeric), most-frequent (categorical), fitted inside each training fold.
- **Duplicates:** none in either dataset.
- **Outliers:** only impossible values corrected (UCI potassium 39/47, sodium 4.5 → missing); clinical extremes kept.
- **Encoding:** binary yes/no → 1/0; NHANES race/ethnicity one-hot.
- **Scaling:** standardization (z-score) inside the pipeline.
- **Class imbalance:** class weights / scale_pos_weight / weighted loss / balanced sampling (TabNet) — no oversampling.

## 3.3 Feature engineering
**eGFR (2021 CKD-EPI creatinine, race-free):**
eGFR = 142 × min(Scr/κ, 1)^α × max(Scr/κ, 1)^−1.200 × 0.9938^Age × 1.012 [if female],
κ = 0.7 (F) / 0.9 (M), α = −0.241 (F) / −0.302 (M).

**ACR (mg/g)** = urine albumin (mg/L) ÷ urine creatinine (mg/dL) × 100.

**Label:** ckd_risk = 1 if eGFR < 60 mL/min/1.73 m² or ACR ≥ 30 mg/g (KDIGO G3a+ or A2+).
Because these variables define the label, serum creatinine, eGFR, urine albumin, urine creatinine and ACR are **excluded from model inputs**.
A single measurement cannot confirm chronicity (> 3 months), so the outcome is a **screening estimate**.

## 3.4 Data split and validation
- One stratified 80/20 train/test split (seed 42), saved in the data files.
- 5-fold stratified cross-validation on the training set → mean ± sd.
- Final model trained on the full training set and evaluated once on the test set.
- Deep models use an internal 15% validation split of the training data for early stopping.

## 3.5 Models
| Model | Key settings |
|---|---|
| Logistic Regression | L2, class_weight balanced |
| Random Forest | 300 trees, min_samples_leaf 2, balanced |
| XGBoost | 300 trees, depth 4, lr 0.05, subsample 0.8, scale_pos_weight |
| MLP | 64-32, ReLU, Adam, early stopping |
| DNN | 128-64-32, BatchNorm, Dropout 0.3, Adam lr 1e-3, weighted BCE, early stopping (patience 20) |
| TabNet | n_d = n_a = 16, 4 steps, γ = 1.5, lr 0.02, balanced sampling, early stopping |
All settings: `03_Experiments/configs/experiment_config.json`.

## 3.6 Evaluation
Accuracy, precision, recall (sensitivity), specificity, F1, ROC-AUC, PR-AUC, confusion matrix, Brier score, calibration curves.
Thresholds (0.5, Youden, recall ≥ 0.80) are chosen on out-of-fold training predictions.
Isotonic recalibration fitted on out-of-fold training predictions.

## 3.7 Explainability
SHAP permutation explainer (model-agnostic, original features) for global importance and direction;
LIME for individual patients; overlap of top-5 features as an agreement check.

## 3.8 Cross-dataset evaluation
12 common features with unit harmonization (urea = BUN × 2.14; WBC in 10³/µL). Train on one dataset's training split,
test on the other's test split, compared with within-dataset results on the same test sets.

## 3.9 Survey design
NHANES survey weights (WTMECPRP) are used to estimate population prevalence. Models are trained unweighted;
this is stated as a limitation.

## 3.10 Tools
Python 3.12, pandas, scikit-learn, XGBoost, PyTorch, pytorch-tabnet, SHAP, LIME, matplotlib; VS Code + Jupyter.
