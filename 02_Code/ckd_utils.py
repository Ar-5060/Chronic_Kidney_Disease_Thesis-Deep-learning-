"""
ckd_utils.py
============
Shared code for the thesis:
  "An Explainable Deep Learning-Based Framework for Early Chronic Kidney
   Disease (CKD) Risk Screening Using Clinical Data"

All notebooks in 02_Code import this file, so every experiment uses exactly
the same cleaning, features, models, metrics and train/test split.

Sections
  1. Paths and config
  2. UCI CKD dataset
  3. NHANES 2017-March 2020 dataset (merge, eGFR, ACR, label)
  4. Common feature set (UCI <-> NHANES)
  5. Models (LR, RF, XGBoost, MLP, DNN, TabNet) inside leakage-free pipelines
  6. Metrics, cross-validation, threshold helpers
  7. Saving results and the experiment log
"""

import contextlib
import io
import json
import random
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. Paths and config  (relative to the project folder -> works on any PC)
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]          # Chronic_Kidney_Disease/
DATA_RAW = ROOT / "01_Data" / "raw"
DATA_PROCESSED = ROOT / "01_Data" / "processed"
CONFIG_PATH = ROOT / "03_Experiments" / "configs" / "experiment_config.json"
LOG_DIR = ROOT / "03_Experiments" / "logs"
MODEL_DIR = ROOT / "03_Experiments" / "saved_models"
PRED_DIR = ROOT / "03_Experiments" / "predictions"
FIGURES = ROOT / "04_Results" / "figures"
TABLES = ROOT / "04_Results" / "tables"

for _d in [DATA_PROCESSED, LOG_DIR, MODEL_DIR, PRED_DIR, FIGURES, TABLES]:
    _d.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, encoding="utf-8") as _f:
    CONFIG = json.load(_f)
SEED = CONFIG["seed"]

# Plot colours used in every figure
BLUE, ORANGE, GRAY = "#2a6fdb", "#e8833a", "#9aa3ad"


def set_seed(seed=SEED):
    """Make results reproducible (numpy, python, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# =============================================================================
# 2. UCI CKD dataset
# =============================================================================
UCI_NUMERIC = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod",
               "pot", "hemo", "pcv", "wbcc", "rbcc"]
UCI_BINARY = {  # column -> value that becomes 1
    "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "present",
    "htn": "yes", "dm": "yes", "cad": "yes", "appet": "poor",
    "pe": "yes", "ane": "yes",
}
UCI_FEATURES = UCI_NUMERIC + list(UCI_BINARY)


def load_uci(path=None):
    """Load and clean the UCI CKD CSV. Target column: `ckd` (1 = CKD)."""
    path = path or DATA_RAW / "UCI" / "chronic_kidney_disease.csv"
    df = pd.read_csv(path)

    # Remove stray spaces/tabs (some copies of this dataset have "\tno", "ckd\t")
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip()
            df[col] = df[col].replace({"?": pd.NA, "": pd.NA})

    for col in UCI_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Data-entry typos (physiologically impossible) -> missing:
    #   potassium 39 and 47 mEq/L (probably 3.9 / 4.7), sodium 4.5 mEq/L
    df.loc[df["pot"] > 15, "pot"] = np.nan
    df.loc[df["sod"] < 100, "sod"] = np.nan

    for col, positive in UCI_BINARY.items():
        is_missing = df[col].isna()
        df[col] = (df[col] == positive).astype(float)
        df.loc[is_missing, col] = np.nan

    df["ckd"] = (df["class"] == "ckd").astype(int)
    return df.drop(columns=["class"])


# =============================================================================
# 3. NHANES 2017-March 2020
# =============================================================================
NHANES_FILES = ["P_DEMO", "P_ALB_CR", "P_BIOPRO", "P_BPXO",
                "P_BMX", "P_DIQ", "P_BPQ", "P_CBC"]


def read_nhanes_file(name, folder=None):
    folder = folder or DATA_RAW / "NHANES"
    df = pd.read_csv(Path(folder) / f"{name}.csv", encoding="utf-8-sig")
    # NHANES (SAS export) stores exact zero as 5.4e-79 -> make it 0
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-30, 0.0)
    df["SEQN"] = df["SEQN"].astype(int)
    return df


def egfr_ckd_epi_2021(scr_mg_dl, age, female):
    """2021 CKD-EPI creatinine equation (race-free), mL/min/1.73 m^2.

    eGFR = 142 * min(Scr/k,1)^a * max(Scr/k,1)^-1.200 * 0.9938^age * 1.012[female]
    k = 0.7 (F) / 0.9 (M);   a = -0.241 (F) / -0.302 (M)
    """
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age, dtype=float)
    female = np.asarray(female, dtype=bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    ratio = scr / k
    return (142 * np.minimum(ratio, 1) ** a * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def _yes_no(series):
    """NHANES questionnaire code: 1 = yes, 2 = no, 7/9 = refused/don't know -> NaN."""
    return series.map({1: 1.0, 2: 0.0})


def build_nhanes(min_age=None):
    """Merge the 8 NHANES files on SEQN and create eGFR, ACR and the label.

    Column groups in the result:
      * ID / survey design : SEQN, survey_weight_mec, psu, strata
      * label_*            : creatinine, eGFR, urine albumin/creatinine, ACR
                             -> used ONLY to build the label, NEVER as model input
      * NHANES_INPUTS      : leakage-free model inputs
      * ckd_risk           : 1 = eGFR < 60 or ACR >= 30 mg/g
    """
    min_age = CONFIG["nhanes_min_age"] if min_age is None else min_age
    t = {name: read_nhanes_file(name) for name in NHANES_FILES}

    demo = t["P_DEMO"]
    # adults who visited the mobile exam centre (RIDSTATR == 2 -> lab data exist)
    demo = demo[(demo["RIDAGEYR"] >= min_age) & (demo["RIDSTATR"] == 2)]
    out = pd.DataFrame({
        "SEQN": demo["SEQN"],
        "age": demo["RIDAGEYR"],
        "female": (demo["RIAGENDR"] == 2).astype(float),
        "race_eth": demo["RIDRETH3"],            # category code 1-7
        "income_poverty_ratio": demo["INDFMPIR"],
        "survey_weight_mec": demo["WTMECPRP"],    # prevalence reporting only
        "psu": demo["SDMVPSU"],
        "strata": demo["SDMVSTRA"],
    })

    bp = t["P_BPXO"]
    bp = pd.DataFrame({"SEQN": bp["SEQN"],
                       "sbp": bp[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1),
                       "dbp": bp[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)})

    bmx = t["P_BMX"][["SEQN", "BMXBMI", "BMXWAIST"]].rename(
        columns={"BMXBMI": "bmi", "BMXWAIST": "waist_cm"})

    diq = t["P_DIQ"]
    diq = pd.DataFrame({"SEQN": diq["SEQN"],
                        "diabetes": _yes_no(diq["DIQ010"]),
                        "prediabetes_borderline": (diq["DIQ010"] == 3).astype(float)})
    diq.loc[diq["prediabetes_borderline"] == 1, "diabetes"] = 0.0

    bpq = t["P_BPQ"]
    bpq = pd.DataFrame({"SEQN": bpq["SEQN"], "hypertension": _yes_no(bpq["BPQ020"])})

    bio = t["P_BIOPRO"]
    bio = pd.DataFrame({
        "SEQN": bio["SEQN"],
        "bun": bio["LBXSBU"],                  # blood urea nitrogen, mg/dL
        "glucose": bio["LBXSGL"],              # serum glucose (non-fasting), mg/dL
        "sodium": bio["LBXSNASI"],             # mmol/L
        "potassium": bio["LBXSKSI"],           # mmol/L
        "serum_albumin": bio["LBXSAL"],        # g/dL (blood, not urine)
        "uric_acid": bio["LBXSUA"],            # mg/dL
        "label_serum_creatinine": bio["LBXSCR"],   # mg/dL  -> LABEL ONLY
    })

    cbc = t["P_CBC"]
    cbc = pd.DataFrame({"SEQN": cbc["SEQN"],
                        "hemoglobin": cbc["LBXHGB"],    # g/dL
                        "hematocrit": cbc["LBXHCT"],    # %
                        "wbc": cbc["LBXWBCSI"],         # 1000 cells/uL
                        "rbc": cbc["LBXRBCSI"]})        # million cells/uL

    alb = t["P_ALB_CR"]
    alb = pd.DataFrame({"SEQN": alb["SEQN"],
                        "label_urine_albumin": alb["URXUMA"],      # mg/L
                        "label_urine_creatinine": alb["URXUCR"]})  # mg/dL
    # ACR (mg/g) = albumin (mg/L) / creatinine (mg/dL) * 100
    alb["label_acr_mg_g"] = alb["label_urine_albumin"] / alb["label_urine_creatinine"] * 100

    for part in [bp, bmx, diq, bpq, bio, cbc, alb]:
        out = out.merge(part, on="SEQN", how="left")

    out["label_egfr"] = egfr_ckd_epi_2021(out["label_serum_creatinine"],
                                          out["age"], out["female"] == 1)

    has_both = out["label_egfr"].notna() & out["label_acr_mg_g"].notna()
    positive = (out["label_egfr"] < 60) | (out["label_acr_mg_g"] >= 30)
    out["ckd_risk"] = np.where(has_both, positive.astype(float), np.nan)
    out["label_egfr_lt60"] = (out["label_egfr"] < 60).astype(float).where(out["label_egfr"].notna())
    out["label_acr_ge30"] = (out["label_acr_mg_g"] >= 30).astype(float).where(out["label_acr_mg_g"].notna())
    return out.reset_index(drop=True)


# Leakage-free model inputs (NO creatinine / eGFR / urine albumin / ACR)
NHANES_INPUTS = ["age", "female", "race_eth", "income_poverty_ratio",
                 "sbp", "dbp", "bmi", "waist_cm",
                 "diabetes", "prediabetes_borderline", "hypertension",
                 "bun", "glucose", "sodium", "potassium", "serum_albumin", "uric_acid",
                 "hemoglobin", "hematocrit", "wbc", "rbc"]
NHANES_CATEGORICAL = ["race_eth"]
NHANES_LABEL_ONLY = ["label_serum_creatinine", "label_egfr", "label_urine_albumin",
                     "label_urine_creatinine", "label_acr_mg_g",
                     "label_egfr_lt60", "label_acr_ge30"]
NHANES_DESIGN = ["survey_weight_mec", "psu", "strata"]

RACE_LABELS = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
               4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}


# =============================================================================
# 4. Common feature set (cross-dataset testing, RQ5)
# =============================================================================
# UCI `bu` = blood UREA (mg/dL); NHANES gives BUN -> urea = BUN * 2.14
# UCI `bp` = diastolic BP; UCI `wbcc` is cells/uL (NHANES: 1000 cells/uL)
# Serum creatinine is excluded: it defines the NHANES label.
COMMON_FEATURES = ["age", "dbp", "glucose", "blood_urea", "sodium", "potassium",
                   "hemoglobin", "hematocrit", "wbc", "rbc", "hypertension", "diabetes"]


def uci_common(uci):
    df = pd.DataFrame({
        "age": uci["age"], "dbp": uci["bp"], "glucose": uci["bgr"],
        "blood_urea": uci["bu"], "sodium": uci["sod"], "potassium": uci["pot"],
        "hemoglobin": uci["hemo"], "hematocrit": uci["pcv"],
        "wbc": uci["wbcc"] / 1000, "rbc": uci["rbcc"],
        "hypertension": uci["htn"], "diabetes": uci["dm"],
    })
    df["target"] = uci["ckd"].astype(int).values
    return df


def nhanes_common(nh):
    nh = nh[nh["ckd_risk"].notna()]
    df = pd.DataFrame({
        "age": nh["age"], "dbp": nh["dbp"], "glucose": nh["glucose"],
        "blood_urea": nh["bun"] * 2.14, "sodium": nh["sodium"],
        "potassium": nh["potassium"], "hemoglobin": nh["hemoglobin"],
        "hematocrit": nh["hematocrit"], "wbc": nh["wbc"], "rbc": nh["rbc"],
        "hypertension": nh["hypertension"], "diabetes": nh["diabetes"],
    })
    df["target"] = nh["ckd_risk"].astype(int).values
    return df


def add_split_column(df, target, test_size=None, seed=SEED):
    """Add a fixed 'split' column (train/test), stratified by the target."""
    test_size = CONFIG["test_size"] if test_size is None else test_size
    idx_tr, idx_te = train_test_split(df.index, test_size=test_size,
                                      stratify=df[target], random_state=seed)
    df = df.copy()
    df["split"] = "train"
    df.loc[idx_te, "split"] = "test"
    return df


def get_train_test(df, features, target):
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    return tr[features], tr[target].astype(int), te[features], te[target].astype(int)


# =============================================================================
# 5. Models
# =============================================================================
class TorchDNNClassifier(BaseEstimator, ClassifierMixin):
    """Deep feed-forward neural network (PyTorch) with a scikit-learn interface.

    Architecture: [Linear -> BatchNorm -> ReLU -> Dropout] x len(hidden_layers) -> Linear(1)
    Loss: BCEWithLogits with pos_weight (handles class imbalance)
    Early stopping on an internal 15% validation split of the TRAINING data.
    """

    def __init__(self, hidden_layers=(128, 64, 32), dropout=0.3, lr=1e-3,
                 weight_decay=1e-4, batch_size=128, max_epochs=200, patience=20,
                 pos_weight=1.0, random_state=SEED):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.pos_weight = pos_weight
        self.random_state = random_state

    def _build(self, n_in):
        import torch.nn as nn
        layers, prev = [], n_in
        for h in self.hidden_layers:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch
        set_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, stratify=y,
                                                  random_state=self.random_state)
        Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
        Xv, yv = torch.tensor(X_va), torch.tensor(y_va)

        self.model_ = self._build(X.shape[1])
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(self.pos_weight)))
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(self.random_state)

        best_loss, best_state, wait = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(len(Xt), generator=gen)
            for i in range(0, len(Xt), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:           # BatchNorm needs >= 2 rows
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(Xv).squeeze(1), yv).item()
            self.history_.append(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.n_epochs_ = epoch + 1
        return self

    def predict_proba(self, X):
        import torch
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).squeeze(1)
            p = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TabNetWrapper(BaseEstimator, ClassifierMixin):
    """TabNet (attention-based tabular deep learning) with a scikit-learn interface.

    Early stopping on an internal 15% validation split of the TRAINING data.
    weights=1 -> balanced sampling of the two classes during training.
    """

    def __init__(self, n_d=16, n_a=16, n_steps=4, gamma=1.5, lr=0.02, batch_size=256,
                 virtual_batch_size=128, max_epochs=200, patience=20, random_state=SEED):
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
        set_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, stratify=y,
                                                  random_state=self.random_state)
        bs = min(self.batch_size, len(X_tr))
        vbs = min(self.virtual_batch_size, bs)
        self.model_ = TabNetClassifier(n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
                                       gamma=self.gamma, seed=self.random_state, verbose=0,
                                       optimizer_fn=torch.optim.Adam,
                                       optimizer_params={"lr": self.lr},
                                       device_name="cpu")
        with contextlib.redirect_stdout(io.StringIO()):   # hide TabNet's "Early stopping" print
            self.model_.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric=["auc"],
                            max_epochs=self.max_epochs, patience=self.patience,
                            batch_size=bs, virtual_batch_size=vbs, weights=1,
                            drop_last=len(X_tr) > bs)
        self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


ML_MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
DL_MODELS = ["MLP", "DNN", "TabNet"]
ALL_MODELS = ML_MODELS + DL_MODELS


def make_preprocessor(numeric_cols, categorical_cols=()):
    """Median imputation + standard scaling (+ one-hot for categories).

    It lives INSIDE every model pipeline, so during cross-validation it is
    fitted on the training folds only -> no data leakage.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    transformers = [("num", numeric, list(numeric_cols))]
    if categorical_cols:
        cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        transformers.append(("cat", cat, list(categorical_cols)))
    return ColumnTransformer(transformers)


def make_model(name, features, categorical_cols=(), pos_weight=1.0):
    """Return a full Pipeline(preprocessing -> classifier) for a model name."""
    p = CONFIG["models"]
    numeric_cols = [c for c in features if c not in categorical_cols]
    if name == "Logistic Regression":
        clf = LogisticRegression(**p["LogisticRegression"])
    elif name == "Random Forest":
        clf = RandomForestClassifier(**p["RandomForest"], random_state=SEED, n_jobs=-1)
    elif name == "XGBoost":
        clf = XGBClassifier(**p["XGBoost"], scale_pos_weight=pos_weight,
                            eval_metric="logloss", random_state=SEED, n_jobs=-1)
    elif name == "MLP":
        q = dict(p["MLP"])
        q["hidden_layer_sizes"] = tuple(q["hidden_layer_sizes"])
        clf = MLPClassifier(**q, early_stopping=True, random_state=SEED)
    elif name == "DNN":
        q = dict(p["DNN"])
        q["hidden_layers"] = tuple(q["hidden_layers"])
        clf = TorchDNNClassifier(**q, pos_weight=pos_weight)
    elif name == "TabNet":
        clf = TabNetWrapper(**p["TabNet"])
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("pre", make_preprocessor(numeric_cols, categorical_cols)), ("clf", clf)])


# =============================================================================
# 6. Metrics, cross-validation, thresholds
# =============================================================================
def compute_metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


METRIC_COLS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier"]


def evaluate_models(model_names, X_tr, y_tr, X_te, y_te, categorical_cols=(),
                    dataset="", n_folds=None, verbose=True):
    """For each model:
         1. 5-fold stratified CV on the TRAINING set (fold metrics + out-of-fold probs)
         2. fit on the full training set, predict the held-out TEST set once

    Returns (results DataFrame, fitted models dict, oof_probs DataFrame, test_probs DataFrame)
    """
    n_folds = n_folds or CONFIG["cv_folds"]
    features = list(X_tr.columns)
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    oof_probs = pd.DataFrame({"y_true": y_tr.values}, index=X_tr.index)
    test_probs = pd.DataFrame({"y_true": y_te.values}, index=X_te.index)
    for name in model_names:
        start = datetime.now()
        base = make_model(name, features, categorical_cols, pos_weight)
        oof = np.zeros(len(X_tr))
        fold_scores = []
        for tr_idx, va_idx in cv.split(X_tr, y_tr):
            m = clone(base).fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            p = m.predict_proba(X_tr.iloc[va_idx])[:, 1]
            oof[va_idx] = p
            fold_scores.append(compute_metrics(y_tr.iloc[va_idx], p))
        fold_df = pd.DataFrame(fold_scores)

        model = clone(base).fit(X_tr, y_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        test_m = compute_metrics(y_te, p_te)

        row = {"dataset": dataset, "model": name}
        for c in METRIC_COLS:
            row[f"cv_{c}"] = fold_df[c].mean()
            row[f"cv_{c}_sd"] = fold_df[c].std()
        for c in METRIC_COLS + ["tp", "fp", "tn", "fn"]:
            row[f"test_{c}"] = test_m[c]
        row["seconds"] = (datetime.now() - start).total_seconds()
        rows.append(row)
        fitted[name] = model
        oof_probs[name] = oof
        test_probs[name] = p_te
        if verbose:
            print(f"{name:<20} CV ROC-AUC {row['cv_roc_auc']:.3f} ± {row['cv_roc_auc_sd']:.3f} | "
                  f"test ROC-AUC {test_m['roc_auc']:.3f} | {row['seconds']:.0f}s")
    return pd.DataFrame(rows), fitted, oof_probs, test_probs


def summary_table(results, cols=("roc_auc", "pr_auc", "recall", "specificity", "f1", "brier")):
    """Compact table: CV mean ± sd and test value for the main metrics."""
    out = pd.DataFrame(index=results["model"])
    for c in cols:
        out[f"CV {c}"] = [f"{m:.3f} ± {s:.3f}" for m, s in
                          zip(results[f"cv_{c}"], results[f"cv_{c}_sd"])]
        out[f"Test {c}"] = results[f"test_{c}"].round(3).values
    return out


def threshold_for_recall(y_true, prob, target_recall):
    """Highest threshold whose recall >= target (keeps specificity as high as possible)."""
    fpr, tpr, thr = roc_curve(y_true, prob)
    ok = np.where(tpr >= target_recall)[0]
    return float(min(thr[ok[0]], 1.0))


def threshold_youden(y_true, prob):
    """Threshold maximising Youden's J = sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y_true, prob)
    return float(min(thr[np.argmax(tpr - fpr)], 1.0))


# =============================================================================
# 7. Saving results and the experiment log
# =============================================================================
def save_table(df, name, index=False):
    path = TABLES / f"{name}.csv"
    df.to_csv(path, index=index)
    print("saved:", path.relative_to(ROOT))
    return path


def save_figure(fig, name):
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("saved:", path.relative_to(ROOT))
    return path


LOG_COLUMNS = ["timestamp", "notebook", "dataset", "model", "cv_roc_auc", "cv_roc_auc_sd",
               "test_roc_auc", "test_pr_auc", "test_recall", "test_specificity",
               "test_f1", "test_brier", "note"]


def log_experiment(notebook, results, note=""):
    """Append one row per model to 03_Experiments/logs/experiment_log.csv (fixed columns)."""
    log = results.copy()
    log["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log["notebook"] = notebook
    log["note"] = note
    log = log.reindex(columns=LOG_COLUMNS)
    path = LOG_DIR / "experiment_log.csv"
    log.round(4).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"logged {len(log)} rows -> {path.relative_to(ROOT)}")


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
