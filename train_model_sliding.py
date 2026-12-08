"""
EduPredict — train_model_sliding.py
═══════════════════════════════════════════════════════════════════════════
Sliding-window model: "two previous semesters → next semester's outcome"

The dataset has no Semester 4, so the model cannot learn Sem 4 directly.
Instead it learns the general pattern from a step we CAN check:

    Train :  Sem 1 + Sem 2 inputs  →  actual Sem 3 outcome  (known)
    Use   :  Sem 2 + Sem 3 inputs  →  predicted Sem 4 outcome

Features use relative names (Prev = semester before last, Last = last
semester), so the same model works when the window slides forward.

Unlike train_model.py / train_model_sem3.py, the label is built ONLY from
the target semester, which the model never sees as input. There is no
target leakage, so the accuracy here is an honest estimate.

"At risk next semester" = in that semester the student has
    CGPA < 2.5  OR  attendance < 64.3%  OR  any subject barred
    OR  2+ subjects failed  OR  total carry < 72/180

Outputs (new files; the existing models are not touched):
  model/model_sliding.pkl, model/features_sliding.pkl
  outputs/predictions_sliding.csv
  outputs/feature_importance_sliding.png, outputs/confusion_matrix_sliding.png
═══════════════════════════════════════════════════════════════════════════
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Student_Performance_Enhanced.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "model")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

SUBJECTS = ["Math", "Science", "English"]
CAT_COLS = ["Gender", "Ethnicity", "ParentalEducation", "StudyMethod",
            "Tutoring", "Extracurricular", "Sports", "Music", "Volunteering"]

# Per-semester columns copied into the window (before the Prev_/Last_ prefix)
SEM_COLS = ["AttendancePct", "TotalAbsences", "BarredCount", "CGPA",
            "TotalCarry", "TotalFinal", "TotalMarks", "SubjectsFailed"]
SUBJ_COLS = ["Absences", "CarryTotal", "FinalExam", "GradePoint"]


def at_risk(df: pd.DataFrame, sem: str) -> pd.Series:
    """Outcome of ONE semester, using only that semester's results."""
    return ((df[f"{sem}_CGPA"] < 2.5) |
            (df[f"{sem}_AttendancePct"] < 64.3) |
            (df[f"{sem}_BarredCount"] > 0) |
            (df[f"{sem}_SubjectsFailed"] >= 2) |
            (df[f"{sem}_TotalCarry"] < 72)).astype(int)


def window(df: pd.DataFrame, prev: str, last: str) -> pd.DataFrame:
    """Build relative features from two consecutive semesters."""
    out = pd.DataFrame(index=df.index)
    for tag, sem in (("Prev", prev), ("Last", last)):
        for col in SEM_COLS:
            out[f"{tag}_{col}"] = df[f"{sem}_{col}"]
        for subj in SUBJECTS:
            for col in SUBJ_COLS:
                out[f"{tag}_{subj}_{col}"] = df[f"{sem}_{subj}_{col}"]
        gps = df[[f"{sem}_{s}_GradePoint" for s in SUBJECTS]]
        out[f"{tag}_MinGradePoint"] = gps.min(axis=1)
        out[f"{tag}_AtRisk"] = at_risk(df, sem)

    # Direction of travel between the two semesters
    for col in ("AttendancePct", "CGPA", "TotalCarry", "TotalFinal", "SubjectsFailed"):
        out[f"Delta_{col}"] = out[f"Last_{col}"] - out[f"Prev_{col}"]
    out["Window_AvgCGPA"] = (out["Prev_CGPA"] + out["Last_CGPA"]) / 2

    out["StudyTimeWeekly"] = df["StudyTimeWeekly"]
    for col in CAT_COLS:
        out[col + "_enc"] = df[col + "_enc"]
    return out


print("=" * 64)
print("  EduPredict — Sliding-Window Model (2 semesters → next)")
print("=" * 64)

print("\n[1/6] Loading dataset...")
df = pd.read_excel(DATA_PATH)
print(f"      {df.shape[0]:,} students × {df.shape[1]} columns")

# Fixed category codes, saved so the app can encode new students the same way
categories = {col: sorted(df[col].astype(str).unique()) for col in CAT_COLS}
for col in CAT_COLS:
    df[col + "_enc"] = df[col].astype(str).map({v: i for i, v in enumerate(categories[col])})

print("\n[2/6] Building windows...")
X_train_window = window(df, "Sem1", "Sem2")     # what the model learns from
y_all          = at_risk(df, "Sem3")            # the real Sem 3 outcome
X_use_window   = window(df, "Sem2", "Sem3")     # slid forward, for Sem 4
FEATURES = list(X_train_window.columns)
print(f"      Train window : Sem 1 + Sem 2 → Sem 3 outcome   ({len(FEATURES)} features)")
print(f"      Use window   : Sem 2 + Sem 3 → Sem 4 prediction")
n1 = int(y_all.sum())
print(f"      Sem 3 outcome: {len(y_all) - n1:,} safe, {n1:,} at risk ({n1 / len(y_all) * 100:.1f}%)")

print("\n[3/6] Splitting 70 / 15 / 15 (seed 42)...")
X_temp, X_test, y_temp, y_test = train_test_split(
    X_train_window, y_all, test_size=0.15, random_state=42, stratify=y_all)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15 / 0.85, random_state=42, stratify=y_temp)
print(f"      Train {len(X_train):,} · Validation {len(X_val):,} · Test {len(X_test):,}")

print("\n[4/6] Training XGBoost with early stopping...")
model = XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.05,
                      subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                      early_stopping_rounds=50, random_state=42, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
best_trees = model.best_iteration + 1
print(f"      Early stopping chose {best_trees} trees")

print("\n[5/6] Evaluating...")
val_proba = model.predict_proba(X_val)[:, 1]
y_proba   = model.predict_proba(X_test)[:, 1]
y_pred    = (y_proba >= 0.5).astype(int)
acc, f1, auc = accuracy_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

cv_model = XGBClassifier(**{**model.get_params(), "n_estimators": best_trees,
                            "early_stopping_rounds": None})
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc = cross_val_score(cv_model, X_temp, y_temp, cv=cv, scoring="accuracy", n_jobs=-1)
cv_auc = cross_val_score(cv_model, X_temp, y_temp, cv=cv, scoring="roc_auc", n_jobs=-1)

# Simple baseline: "next semester will look like the last one"
base_pred = X_test["Last_AtRisk"]
base_acc  = accuracy_score(y_test, base_pred)
base_f1   = f1_score(y_test, base_pred)
majority  = max(y_test.mean(), 1 - y_test.mean())

print("\n" + "=" * 64)
print("  RESULTS — predicting the real Sem 3 outcome from Sem 1–2")
print("=" * 64)
print(f"  Validation : accuracy {accuracy_score(y_val, val_proba >= 0.5):.4f}   "
      f"ROC-AUC {roc_auc_score(y_val, val_proba):.4f}")
print(f"  Test       : accuracy {acc:.4f}   F1 {f1:.4f}   ROC-AUC {auc:.4f}")
print(f"  5-fold CV  : accuracy {cv_acc.mean():.4f} ± {cv_acc.std():.4f}   "
      f"ROC-AUC {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print("\n  Baselines on the same test set:")
print(f"    Always guess the bigger class        : accuracy {majority:.4f}")
print(f"    Repeat last semester's outcome       : accuracy {base_acc:.4f}   F1 {base_f1:.4f}")
print("\n  Confusion matrix (test):")
print(f"    Safe, correctly safe     : {cm[0, 0]:>4}    Safe, wrongly flagged : {cm[0, 1]:>4}")
print(f"    At-risk, missed          : {cm[1, 0]:>4}    At-risk, caught       : {cm[1, 1]:>4}")
print()
print(classification_report(y_test, y_pred, target_names=["Safe", "At-Risk"]))

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("  Top 10 features:")
for i, (feat, imp) in enumerate(fi.head(10).items(), 1):
    print(f"    {i:2}. {feat:<28} {imp:.4f}")

print("\n[6/6] Saving (new files only)...")
joblib.dump(model, os.path.join(MODEL_DIR, "model_sliding.pkl"))
joblib.dump({"features": FEATURES, "categories": categories},
            os.path.join(MODEL_DIR, "features_sliding.pkl"))

def risk_level(p):
    return "High Risk" if p >= 0.70 else "Medium Risk" if p >= 0.40 else "Low Risk"

sem4_proba = model.predict_proba(X_use_window[FEATURES])[:, 1]
pred = pd.DataFrame({
    "StudentID": df["StudentID"],
    "Sem3_actual_at_risk": y_all,
    "Sem4_risk_probability": sem4_proba.round(4),
    "Sem4_prediction": np.where(sem4_proba >= 0.5, "At-Risk", "Safe"),
    "Sem4_risk_level": [risk_level(p) for p in sem4_proba],
})
pred.to_csv(os.path.join(OUT_DIR, "predictions_sliding.csv"), index=False)

top = fi.head(15).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top.index, top.values, color="#1565C0", height=0.65)
ax.set_title("Top 15 Features — Sliding-Window Model (Sem 1–2 → Sem 3)",
             fontsize=12, fontweight="bold", color="#0B1E3D")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "feature_importance_sliding.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Safe", "At-Risk"]).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix — Sliding-Window Model", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_sliding.png"), dpi=150)
plt.close()
print("      model_sliding.pkl, features_sliding.pkl → model/")
print("      predictions_sliding.csv + 2 charts       → outputs/")

rl = pred["Sem4_risk_level"].value_counts()
print(f"\n  Predicted Sem 4 (window slid to Sem 2–3): High {rl.get('High Risk', 0):,} · "
      f"Medium {rl.get('Medium Risk', 0):,} · Low {rl.get('Low Risk', 0):,}")
print("=" * 64 + "\n")
