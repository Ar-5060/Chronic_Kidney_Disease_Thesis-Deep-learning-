# Data Dictionary

## Raw data
| Folder | Files | Source |
|---|---|---|
| `raw/UCI/` | `chronic_kidney_disease.csv` (400 rows, 24 features + class) | UCI Machine Learning Repository |
| `raw/NHANES/` | P_DEMO, P_ALB_CR, P_BIOPRO, P_BPXO, P_BMX, P_DIQ, P_BPQ, P_CBC | CDC NHANES 2017–March 2020 (pre-pandemic) |

## Processed data (created by `02_Code/01_Data_Preparation_EDA.ipynb`)
| File | Rows | Use |
|---|---|---|
| `uci_clean.csv` | 400 | UCI benchmark. Target `ckd` (1 = CKD). Column `split` = train/test |
| `nhanes_model_ready.csv` | 8,114 | **Main modelling file.** Leakage-free inputs + `ckd_risk` + `split` |
| `nhanes_screening_full.csv` | 8,114 | Same people + `label_*` columns + survey design. For description only |
| `uci_common.csv`, `nhanes_common.csv` | 400 / 8,114 | 12 common features, target `target`, for cross-dataset tests |

## NHANES columns
| Column | NHANES variable | Unit / coding | Role |
|---|---|---|---|
| SEQN | SEQN | respondent ID | ID |
| age | RIDAGEYR | years (80 = 80+) | input |
| female | RIAGENDR | 1 = female, 0 = male | input |
| race_eth | RIDRETH3 | 1 Mexican Am., 2 Other Hisp., 3 NH White, 4 NH Black, 6 NH Asian, 7 Other | input (one-hot) |
| income_poverty_ratio | INDFMPIR | 0–5 | input |
| sbp, dbp | BPXOSY1-3, BPXODI1-3 | mmHg, mean of 3 oscillometric readings | input |
| bmi | BMXBMI | kg/m² | input |
| waist_cm | BMXWAIST | cm | input |
| diabetes | DIQ010 | 1 = doctor told diabetes, 0 = no/borderline | input |
| prediabetes_borderline | DIQ010 = 3 | 1 = borderline | input |
| hypertension | BPQ020 | 1 = ever told high BP | input |
| bun | LBXSBU | blood urea nitrogen, mg/dL | input |
| glucose | LBXSGL | serum glucose (non-fasting), mg/dL | input |
| sodium, potassium | LBXSNASI, LBXSKSI | mmol/L | input |
| serum_albumin | LBXSAL | g/dL (blood) | input |
| uric_acid | LBXSUA | mg/dL | input |
| hemoglobin | LBXHGB | g/dL | input |
| hematocrit | LBXHCT | % | input |
| wbc | LBXWBCSI | 1000 cells/µL | input |
| rbc | LBXRBCSI | million cells/µL | input |
| label_serum_creatinine | LBXSCR | mg/dL | **label only** |
| label_egfr | computed | mL/min/1.73 m², 2021 CKD-EPI | **label only** |
| label_urine_albumin | URXUMA | mg/L | **label only** |
| label_urine_creatinine | URXUCR | mg/dL | **label only** |
| label_acr_mg_g | computed | albumin / creatinine × 100, mg/g | **label only** |
| label_egfr_lt60, label_acr_ge30 | computed | 0/1 | description |
| ckd_risk | computed | 1 = eGFR < 60 or ACR ≥ 30 | **target** |
| survey_weight_mec, psu, strata | WTMECPRP, SDMVPSU, SDMVSTRA | survey design | prevalence only |

## UCI columns
age (years), bp (diastolic, mmHg), sg (specific gravity), al (albumin 0–5), su (sugar 0–5), rbc/pc (normal/abnormal → 0/1),
pcc/ba (present → 1), bgr (blood glucose random, mg/dL), bu (blood urea, mg/dL), sc (serum creatinine, mg/dL),
sod/pot (mEq/L), hemo (g/dL), pcv (packed cell volume, %), wbcc (cells/µL), rbcc (millions/µL),
htn/dm/cad/pe/ane (yes → 1), appet (poor → 1), **ckd** (target, 1 = CKD).
Fixed typos: pot 39 and 47, sod 4.5 → missing.
