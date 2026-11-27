# Chronic Kidney Disease (CKD) Risk Screening – Thesis Workspace

**Thesis:** An Explainable Deep Learning-Based Framework for Early Chronic Kidney Disease (CKD) Risk Screening Using Clinical Data
**Department:** Software Engineering · **Domain:** AI & Deep Learning · **Data:** UCI CKD + NHANES 2017–March 2020

---

## 1. Folder structure

```
Chronic_Kidney_Disease/
├── 01_Data/
│   ├── raw/UCI/                 chronic_kidney_disease.csv (original)
│   ├── raw/NHANES/              8 NHANES files (P_DEMO, P_ALB_CR, P_BIOPRO, P_BPXO, P_BMX, P_DIQ, P_BPQ, P_CBC)
│   ├── processed/               clean files created by notebook 01
│   └── Data_Dictionary.md       every column explained
├── 02_Code/
│   ├── ckd_utils.py             shared code (cleaning, eGFR/ACR, models, metrics)
│   ├── 01_Data_Preparation_EDA.ipynb
│   ├── 02_Baseline_ML_Models.ipynb          LR, Random Forest, XGBoost
│   ├── 03_Deep_Learning_Models.ipynb        MLP, DNN (PyTorch), TabNet
│   ├── 04_Threshold_Tuning_Calibration.ipynb
│   ├── 05_Feature_Ablation_BUN.ipynb
│   ├── 06_Explainability_SHAP_LIME.ipynb
│   ├── 07_Cross_Dataset_Evaluation.ipynb    UCI <-> NHANES
│   ├── 08_Final_Results_Summary.ipynb       thesis tables + RQ answers
│   └── run_all.py               runs 01 -> 08 in order
├── 03_Experiments/
│   ├── configs/experiment_config.json   seed, split, CV folds, all hyper-parameters
│   ├── logs/experiment_log.csv          one row per model per run (auto)
│   ├── predictions/                     out-of-fold + test probabilities
│   └── saved_models/                    trained LR, XGBoost, DNN (joblib)
├── 04_Results/
│   ├── figures/                 all PNG figures (numbered by notebook)
│   └── tables/                  all CSV tables (08_* = final thesis tables)
├── 05_Notes/                    one note per step: what was done, numbers, what to write
├── 06_Documentation/            proposal, methodology, chapter map
├── .gitignore
├── README.md
└── requirements.txt
```

All paths are **relative**, so the project works wherever you put the folder.

---

## 2. Setup (one time) – Windows PowerShell in VS Code

1. Extract the zip **into** your `Chronic_Kidney_Disease` folder, so `01_Data`, `02_Code`, … are directly inside it.
2. In VS Code: *File → Open Folder* → `Chronic_Kidney_Disease`. If VS Code asks *"Do you trust the authors?"* click **Yes** (otherwise it stays in Restricted Mode and can't run code).
3. Install the extensions **Python** and **Jupyter** (both by Microsoft) if you don't have them.
4. Open a terminal (*Terminal → New Terminal*, it is PowerShell) and run:

```powershell
py -3.12 -m venv .venv                 # or: py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `Activate.ps1` gives a "running scripts is disabled" error, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Installing takes 5–10 minutes (PyTorch is the big one). No GPU is needed.

---

## 3. Run

**Option A – everything at once (≈10–15 min on a laptop):**

```powershell
python 02_Code\run_all.py
```

**Option B – one notebook at a time (best for learning):** open `02_Code\01_Data_Preparation_EDA.ipynb`,
click **Select Kernel** (top right) → **Python Environments** → `.venv`, then **Run All**. Then 02, 03, … 08 in order.
Each notebook needs the files made by the earlier ones.

You can also re-run only some notebooks: `python 02_Code\run_all.py 04 05`.

The zip already contains the outputs of a full run, so you can read the results before running anything.

---

## 4. Key design decisions (say these in your defence)

| Decision | Why |
|---|---|
| UCI and NHANES are **never merged** | different populations, features and label definitions |
| NHANES label: **eGFR < 60 or ACR ≥ 30 mg/g** (2021 CKD-EPI, race-free) | KDIGO CKD criteria |
| Creatinine, eGFR, urine albumin, ACR are **not model inputs** | they create the label → target leakage |
| Label = **screening estimate**, not diagnosis | one NHANES visit can't confirm the 3-month KDIGO rule |
| One fixed **80/20 stratified split** (seed 42) + **5-fold CV** on train | test set used once; fair comparison |
| Imputation/scaling **inside** each pipeline | learned from training folds only → no leakage |
| Thresholds tuned on **out-of-fold** train predictions | test set stays untouched |
| Survey weights only for **prevalence** | keeps modelling simple; stated as a limitation |
| Cross-dataset test uses **12 common features** with unit conversion | only features measured in both datasets |

---

## 5. Main results (from the included run)

| | |
|---|---|
| NHANES adults with label | **8,114** (risk prevalence 18.1% sample, **13.8%** survey-weighted) |
| Best NHANES model (CV ROC-AUC) | **DNN 0.812 ± 0.013**, test ROC-AUC 0.815 |
| Best ML model | Random Forest, CV ROC-AUC 0.808 (DL − ML = +0.003, within CV noise) |
| At recall ≈ 0.80 (screening threshold) | specificity ≈ 0.59–0.65 |
| Top SHAP features (NHANES) | age, BUN, uric acid, hypertension, glucose |
| Without BUN / without any lab test | ROC-AUC drops only ≈ 0.01 / 0.02 |
| UCI benchmark | ROC-AUC 0.99–1.00 (all models) |
| UCI → NHANES | ROC-AUC 0.67–0.75 (vs 0.79–0.80 within NHANES) |

Details and interpretation: `05_Notes/` and `04_Results/tables/08_*`.
