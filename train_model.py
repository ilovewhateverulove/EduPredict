"""
EduPredict — train_model.py
═══════════════════════════════════════════════════════════════════════════
Semester 4 at-risk prediction using the SLIDING-WINDOW method:
"two previous semesters → next semester's outcome"

The dataset has no Semester 4, so the model cannot learn Sem 4 directly.
Instead it learns the general pattern from a step we CAN check:

    Train :  Sem 1 + Sem 2 inputs  →  actual Sem 3 outcome  (known)
    Use   :  Sem 2 + Sem 3 inputs  →  predicted Sem 4 outcome

Features use relative names (Prev = semester before last, Last = last
semester), so the same model works when the window slides forward.
The label comes ONLY from the target semester, which the model never sees
as input, so there is no target leakage and the test accuracy is honest.

IIUM Assessment & Attendance Rules:
  • 14 lectures per subject per semester
  • Max 5 absences per subject — exceed this = BARRED from final exam
  • Barred students automatically fail that subject (Final Exam = 0)
  • Barring threshold: attendance < 64.3% per subject (9/14 classes)

  Subject pass conditions:
    • Carry Total (Quiz+Assignment) ≥ 24/60 (≥ 40% of carry marks)
    • Final Exam ≥ 16/40            (≥ 40% of exam marks)
    • Subject Total ≥ 50/100

  Grade & GPA Point table:
    80–100 → A   4.00    75–79 → A-  3.67    70–74 → B+  3.33
    65–69  → B   3.00    60–64 → B-  2.67    55–59 → C+  2.33
    50–54  → C   2.00    45–49 → D   1.67    40–44 → D-  1.33
    35–39  → E   1.00     0–34 → F   0.00

"At risk" in a semester = in that semester the student has
    CGPA < 2.5  OR  attendance < 64.3%  OR  any subject barred
    OR  2+ subjects failed  OR  total carry < 72/180

Outputs:
  model/model.pkl, model/features.pkl
  outputs/predictions.csv          (full student records + Sem 4 forecast)
  outputs/predictions_sliding.csv  (Sem 4 forecast only, read by the dashboard)
  outputs/feature_importance.png, outputs/confusion_matrix.png
═══════════════════════════════════════════════════════════════════════════
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
warnings.filterwarnings('ignore')
try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise SystemExit("xgboost is required for training. Install it with: pip install xgboost") from exc

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Student_Performance_Enhanced.xlsx')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
OUT_DIR   = os.path.join(BASE_DIR, 'outputs')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR,   exist_ok=True)

SUBJECTS = ['Math', 'Science', 'English']
SEMS     = ['Sem1', 'Sem2', 'Sem3']
CAT_COLS = ['Gender', 'Ethnicity', 'ParentalEducation', 'StudyMethod',
            'Tutoring', 'Extracurricular', 'Sports', 'Music', 'Volunteering']

# Per-semester columns copied into the window (before the Prev_/Last_ prefix)
SEM_COLS  = ['AttendancePct', 'TotalAbsences', 'BarredCount', 'CGPA',
             'TotalCarry', 'TotalFinal', 'TotalMarks', 'SubjectsFailed']
SUBJ_COLS = ['Absences', 'CarryTotal', 'FinalExam', 'GradePoint']


def at_risk(df: pd.DataFrame, sem: str) -> pd.Series:
    """Outcome of ONE semester, using only that semester's results."""
    return ((df[f'{sem}_CGPA'] < 2.5) |
            (df[f'{sem}_AttendancePct'] < 64.3) |
            (df[f'{sem}_BarredCount'] > 0) |
            (df[f'{sem}_SubjectsFailed'] >= 2) |
            (df[f'{sem}_TotalCarry'] < 72)).astype(int)


def window(df: pd.DataFrame, prev: str, last: str) -> pd.DataFrame:
    """Build relative features from two consecutive semesters."""
    out = pd.DataFrame(index=df.index)
    for tag, sem in (('Prev', prev), ('Last', last)):
        for col in SEM_COLS:
            out[f'{tag}_{col}'] = df[f'{sem}_{col}']
        for subj in SUBJECTS:
            for col in SUBJ_COLS:
                out[f'{tag}_{subj}_{col}'] = df[f'{sem}_{subj}_{col}']
        gps = df[[f'{sem}_{s}_GradePoint' for s in SUBJECTS]]
        out[f'{tag}_MinGradePoint']   = gps.min(axis=1)
        out[f'{tag}_LowSubjectCount'] = (gps < 2.00).sum(axis=1)
        out[f'{tag}_AtRisk']          = at_risk(df, sem)

    # Direction of travel between the two semesters
    for col in ('AttendancePct', 'CGPA', 'TotalCarry', 'TotalFinal', 'SubjectsFailed'):
        out[f'Delta_{col}'] = out[f'Last_{col}'] - out[f'Prev_{col}']
    out['Window_AvgCGPA'] = (out['Prev_CGPA'] + out['Last_CGPA']) / 2

    out['StudyTimeWeekly'] = df['StudyTimeWeekly']
    for col in CAT_COLS:
        out[col + '_enc'] = df[col + '_enc']
    return out


def risk_level(prob):
    if prob >= 0.70: return 'High Risk'
    if prob >= 0.40: return 'Medium Risk'
    return 'Low Risk'


print('=' * 64)
print('  EduPredict — Semester 4 At-Risk Prediction (Sliding Window)')
print('=' * 64)


#  STEP 1 — LOAD DATASET
print('\n[1/6] Loading dataset...')
df = pd.read_excel(DATA_PATH)
print(f'      {df.shape[0]:,} students × {df.shape[1]} columns loaded')
print(f'      CGPA range    : {df["AvgCGPA"].min():.2f} – {df["AvgCGPA"].max():.2f}')
print(f'      Attendance    : {df["OverallAttendancePct"].min():.1f}% – {df["OverallAttendancePct"].max():.1f}%')
barred_any = (df['TotalBarredCount'] > 0).sum()
print(f'      Ever barred   : {barred_any:,} students ({barred_any/len(df)*100:.1f}%)')

# Fixed category codes, saved so the app can encode new students the same way
categories = {col: sorted(df[col].astype(str).unique()) for col in CAT_COLS}
for col in CAT_COLS:
    df[col + '_enc'] = df[col].astype(str).map({v: i for i, v in enumerate(categories[col])})


#  STEP 2 — BUILD SLIDING WINDOWS
print('\n[2/6] Building sliding windows...')
X_all   = window(df, 'Sem1', 'Sem2')    # what the model learns from
y_all   = at_risk(df, 'Sem3')           # the real Sem 3 outcome
X_sem4  = window(df, 'Sem2', 'Sem3')    # slid forward, for Sem 4
FEATURES = list(X_all.columns)
print(f'      Train window : Sem 1 + Sem 2 → Sem 3 outcome   ({len(FEATURES)} features)')
print(f'      Use window   : Sem 2 + Sem 3 → Sem 4 prediction')
n1 = int(y_all.sum())
print(f'      Sem 3 outcome: {len(y_all) - n1:,} safe, {n1:,} at risk ({n1 / len(y_all) * 100:.1f}%)')


#  STEP 3 — SPLIT
print('\n[3/6] Splitting 70 / 15 / 15 (seed 42)...')
# Test is held back until final evaluation
X_temp, X_test, y_temp, y_test = train_test_split(
    X_all, y_all, test_size=0.15, random_state=42, stratify=y_all)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15 / 0.85, random_state=42, stratify=y_temp)
print(f'      Training rows  : {len(X_train):,}  (70%)')
print(f'      Validation rows: {len(X_val):,}  (15%)')
print(f'      Test rows      : {len(X_test):,}  (15%)')


#  STEP 4 — TRAIN MODEL
print('\n[4/6] Training XGBoost model...')
model = XGBClassifier(
    n_estimators=1000, max_depth=4, learning_rate=0.05,
    subsample=0.9, colsample_bytree=0.9, eval_metric='logloss',
    early_stopping_rounds=50, random_state=42, n_jobs=-1
)
# Stops adding trees once validation logloss has not improved for 50 rounds
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
best_trees = model.best_iteration + 1
print(f'      Early stopping chose {best_trees} trees')


#  STEP 5 — EVALUATE
print('\n[5/6] Evaluating...')
val_proba = model.predict_proba(X_val)[:, 1]
val_pred  = (val_proba >= 0.5).astype(int)
y_proba   = model.predict_proba(X_test)[:, 1]
y_pred    = (y_proba >= 0.5).astype(int)
acc, f1, auc = accuracy_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

# Cross-validation on train + validation only, so test rows never influence it
cv_model = XGBClassifier(**{**model.get_params(),
                            'n_estimators': best_trees, 'early_stopping_rounds': None})
cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc = cross_val_score(cv_model, X_temp, y_temp, cv=cv, scoring='accuracy', n_jobs=-1)
cv_f1  = cross_val_score(cv_model, X_temp, y_temp, cv=cv, scoring='f1',       n_jobs=-1)
cv_auc = cross_val_score(cv_model, X_temp, y_temp, cv=cv, scoring='roc_auc',  n_jobs=-1)

# Simple baselines on the same test set
majority = max(y_test.mean(), 1 - y_test.mean())
base_pred = X_test['Last_AtRisk']   # "next semester will look like the last one"

print('\n' + '=' * 64)
print('  MODEL EVALUATION — predicting the real Sem 3 outcome from Sem 1–2')
print('=' * 64)
print(f'\n  Validation set (15%, used for early stopping):')
print(f'    Accuracy  : {accuracy_score(y_val, val_pred):.4f}')
print(f'    F1 Score  : {f1_score(y_val, val_pred):.4f}')
print(f'    ROC-AUC   : {roc_auc_score(y_val, val_proba):.4f}')
print(f'\n  Test set (holdout 15%, final result):')
print(f'    Accuracy  : {acc:.4f}  ({acc*100:.2f}%)')
print(f'    F1 Score  : {f1:.4f}')
print(f'    ROC-AUC   : {auc:.4f}')
print(f'\n  5-Fold Cross-Validation (train + validation, test excluded):')
print(f'    Accuracy  : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}')
print(f'    F1 Score  : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}')
print(f'    ROC-AUC   : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}')
print(f'\n  Baselines on the same test set:')
print(f'    Always guess the bigger class  : accuracy {majority:.4f}')
print(f'    Repeat last semester\'s outcome : accuracy {accuracy_score(y_test, base_pred):.4f}'
      f'   F1 {f1_score(y_test, base_pred):.4f}')
print(f'\n  Confusion matrix (test):')
print(f'    True Negative  : {cm[0,0]}')
print(f'    False Positive : {cm[0,1]}')
print(f'    False Negative : {cm[1,0]}')
print(f'    True Positive  : {cm[1,1]}')
print()
print(classification_report(y_test, y_pred, target_names=['Safe', 'At-Risk']))

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print('\n  Top 15 feature importances:')
for i, (feat, imp) in enumerate(fi.head(15).items(), 1):
    bar = '█' * int(imp * 100)
    print(f'    {i:2}. {feat:<38} {bar} {imp:.4f}')


#  STEP 6 — SAVE EVERYTHING
print('\n[6/6] Saving outputs...')
joblib.dump(model, os.path.join(MODEL_DIR, 'model.pkl'))
joblib.dump({'features': FEATURES, 'categories': categories},
            os.path.join(MODEL_DIR, 'features.pkl'))
print('      ✓ model.pkl + features.pkl → model/')

# Feature importance chart
top_fi  = fi.head(15).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
colors  = ['#DC2626' if v >= fi.quantile(0.85) else
           '#D97706' if v >= fi.quantile(0.5)  else '#1565C0' for v in top_fi.values]
bars    = ax.barh(top_fi.index, top_fi.values, color=colors, edgecolor='none', height=0.65)
ax.set_xlabel('Feature Importance', fontsize=11, color='#64748B')
ax.set_title('Top 15 Feature Importances — Sliding Window (Sem 1–2 → Sem 3)',
             fontsize=12, fontweight='bold', color='#0B1E3D', pad=14)
ax.tick_params(axis='both', labelsize=9, colors='#64748B')
ax.spines[['top', 'right', 'bottom']].set_visible(False)
ax.set_facecolor('white'); fig.patch.set_facecolor('white')
ax.xaxis.grid(True, color='#F0F3F9', linewidth=1); ax.set_axisbelow(True)
for bar, val in zip(bars, top_fi.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=9, color='#64748B')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()
print('      ✓ feature_importance.png → outputs/')

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix=cm,
    display_labels=['Safe', 'At-Risk']).plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Confusion Matrix — Sliding Window (test set)',
             fontsize=12, fontweight='bold', color='#0B1E3D', pad=12)
fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()
print('      ✓ confusion_matrix.png → outputs/')

# Sem 4 forecast: the window slid forward to Sem 2 + Sem 3
sem4_proba = model.predict_proba(X_sem4[FEATURES])[:, 1]
df['at_risk']          = y_all                       # actual Sem 3 outcome (training label)
df['risk_probability'] = sem4_proba.round(4)
df['prediction_label'] = np.where(sem4_proba >= 0.5, 'At-Risk', 'Safe')
df['risk_level']       = [risk_level(p) for p in sem4_proba]

# predictions.csv — full student records; Name/Email are for the web app only, never features
output_cols = ['StudentID'] + [c for c in ('FullName', 'Email') if c in df.columns]
output_cols += ['Age', 'Gender', 'Ethnicity', 'ParentalEducation',
                'StudyTimeWeekly', 'StudyMethod', 'Tutoring']
for sem in SEMS:
    for subj in SUBJECTS:
        output_cols += [
            f'{sem}_{subj}_Absences', f'{sem}_{subj}_Attendance',
            f'{sem}_{subj}_Barred',
            f'{sem}_{subj}_Quiz', f'{sem}_{subj}_Assignment',
            f'{sem}_{subj}_CarryTotal', f'{sem}_{subj}_FinalExam',
            f'{sem}_{subj}_Total', f'{sem}_{subj}_Grade',
            f'{sem}_{subj}_GradePoint', f'{sem}_{subj}_PassFail',
        ]
    output_cols += [f'{sem}_TotalAbsences', f'{sem}_AttendancePct',
                    f'{sem}_TotalCarry', f'{sem}_TotalFinal',
                    f'{sem}_TotalMarks', f'{sem}_SubjectsFailed',
                    f'{sem}_BarredCount', f'{sem}_CGPA']
output_cols += [
    'TotalAbsences', 'OverallAttendancePct', 'AttendanceTrend',
    'TotalSubjectsFailed', 'TotalBarredCount',
    'Extracurricular', 'Sports', 'Music', 'Volunteering',
    'AvgCGPA', 'at_risk', 'prediction_label', 'risk_probability', 'risk_level',
]
df[output_cols].to_csv(os.path.join(OUT_DIR, 'predictions.csv'), index=False)
print('      ✓ predictions.csv → outputs/')

# predictions_sliding.csv — the Sem 4 forecast the dashboard reads (load_sliding_risk in app.py)
pd.DataFrame({
    'StudentID':             df['StudentID'],
    'Sem3_actual_at_risk':   y_all,
    'Sem4_risk_probability': df['risk_probability'],
    'Sem4_prediction':       df['prediction_label'],
    'Sem4_risk_level':       df['risk_level'],
}).to_csv(os.path.join(OUT_DIR, 'predictions_sliding.csv'), index=False)
print('      ✓ predictions_sliding.csv → outputs/')

rl = df['risk_level'].value_counts()
print(f'\n  Predicted Sem 4 risk levels (window Sem 2 + Sem 3):')
print(f'    High Risk   : {rl.get("High Risk",   0):,}')
print(f'    Medium Risk : {rl.get("Medium Risk", 0):,}')
print(f'    Low Risk    : {rl.get("Low Risk",    0):,}')
print('\n' + '=' * 64)
print('  Done. Run python app.py to start EduPredict.')
print('=' * 64 + '\n')
