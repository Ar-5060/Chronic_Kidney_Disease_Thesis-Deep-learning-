# 01 · Data Preparation & EDA – Notes
Notebook: `02_Code/01_Data_Preparation_EDA.ipynb`

## What was done
- UCI: stripped stray spaces, converted yes/no etc. to 1/0, fixed 3 impossible values (pot 39, 47; sod 4.5 → missing). No duplicates.
- NHANES: merged 8 files on SEQN, kept adults ≥ 18 who attended the exam (8,965). Kept people with BOTH serum creatinine and urine albumin/creatinine → **8,114**.
- eGFR = 2021 CKD-EPI creatinine (race-free). ACR (mg/g) = urine albumin (mg/L) ÷ urine creatinine (mg/dL) × 100.
- Label `ckd_risk` = eGFR < 60 or ACR ≥ 30.
- Fixed 80/20 stratified split (seed 42) stored in the `split` column.

## Key numbers
| | Value |
|---|---|
| UCI rows / CKD share | 400 / 62.5% |
| UCI most missing | rbc 38%, rbcc 33%, wbcc 27%, pot 22%, sod 22% |
| NHANES labelled adults | 8,114 |
| CKD risk (sample / survey-weighted) | 18.1% / 13.8% |
| eGFR < 60 (weighted) | 5.4% |
| ACR ≥ 30 (weighted) | 10.1% |
| NHANES input missingness | income 14%, BP 9%, waist 4%, others < 2% |
| Risk by age | 18–39: 7%, 40–59: 13%, 60–79: 29%, 80+: 54% |

## What to write (Chapter 4)
- Weighted 13.8% matches published US CKD prevalence (~14%) → label construction is sound.
- Most cases are albuminuria-only (ACR ≥ 30 with eGFR ≥ 60) → early-stage, exactly the screening target.
- UCI is unusual: 62.5% CKD (vs ~14% in population) and mostly advanced disease → why it is "easy".
