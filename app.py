
from flask     import Flask, render_template, request, redirect, url_for, jsonify, session, Response, abort
from functools import wraps
from dotenv    import load_dotenv
from database  import (db, bcrypt, Student, Prediction, LivePrediction,
                       AdminUser, Assessment, AttendanceRecord,
                       Lecturer, ClassSection, RiskNotification, Intervention,
                       normalize_database_url)
import joblib
import pandas  as pd
import os
import re
import secrets
from datetime  import datetime, date
from werkzeug.utils import secure_filename
from sqlalchemy import inspect, true, false

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)


GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
if GEMINI_API_KEY:
    try:
        from google import genai
        from google.genai import types as genai_types
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        GEMINI_ENABLED = True
        print(f"  [OK] Gemini AI configured (model: {GEMINI_MODEL}, key: ...{GEMINI_API_KEY[-6:]})")
    except Exception as e:
        gemini_client = None
        GEMINI_ENABLED = False
        print(f"  [WARN] Gemini import failed: {e}")
else:
    gemini_client = None
    GEMINI_ENABLED = False
    print("  [WARN] GEMINI_API_KEY not found in .env - AI chat disabled.")

app = Flask(__name__)


@app.context_processor
def inject_current_year():
    return {"current_year": date.today().year}


SECRET_KEY = os.environ.get("SECRET_KEY", "").strip()
if not SECRET_KEY:
    raise RuntimeError(
        "SECRET_KEY is not set. Add it to .env or the host's environment, e.g. "
        "SECRET_KEY=<output of: python -c \"import secrets; print(secrets.token_hex(32))\">")
app.secret_key = SECRET_KEY
app.config["SQLALCHEMY_DATABASE_URI"] = normalize_database_url(
    os.environ.get("DATABASE_URL") or "sqlite:///edupredict.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 280,
    "pool_pre_ping": True,
}

# Session cookie: not sent on cross-site POSTs, not readable by JS, HTTPS-only on Render
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SECURE"] = os.environ.get(
    "SESSION_COOKIE_SECURE", "true" if os.environ.get("RENDER") else "false").lower() == "true"


#  CSRF PROTECTION
CSRF_SESSION_KEY = "_csrf_token"
CSRF_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def csrf_token():
    token = session.get(CSRF_SESSION_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        session[CSRF_SESSION_KEY] = token
    return token


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": csrf_token}


@app.before_request
def csrf_protect():
    # Every state-changing request must carry the session's token, as a form
    # field (HTML forms) or an X-CSRFToken header (fetch calls)
    if request.method in CSRF_SAFE_METHODS:
        return None
    expected = session.get(CSRF_SESSION_KEY)
    sent = request.headers.get("X-CSRFToken") or request.form.get("csrf_token")
    if expected and sent and secrets.compare_digest(str(sent), str(expected)):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"success": False,
                        "error": "Your session has expired. Reload the page and try again."}), 400
    # HTML form: send the user back to a fresh copy of the form
    return redirect(request.path)

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin").strip() or "admin"
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "").strip()

# Earlier versions shipped this password in the source code, so it is public
LEGACY_ADMIN_PASSWORD = "edupredict123"
if len(ADMIN_PASSWORD) < 8 or ADMIN_PASSWORD == LEGACY_ADMIN_PASSWORD:
    raise RuntimeError(
        "ADMIN_PASSWORD must be set to a private password of at least 8 characters "
        "(not the old default). Add it to .env or the host's environment.")

DEMO_STUDENT_PASSWORD = os.environ.get("DEMO_STUDENT_PASSWORD", "").strip()


db.init_app(app)
bcrypt.init_app(app)

# ML models 
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads", "sections")
SECTION_MODEL_DIR = os.path.join(BASE_DIR, "model", "sections")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SECTION_MODEL_DIR, exist_ok=True)

# Sliding-window model (train_model.py): two consecutive semesters -> next semester's risk
model        = joblib.load(os.path.join(BASE_DIR, "model", "model.pkl"))
_sliding_meta = joblib.load(os.path.join(BASE_DIR, "model", "features.pkl"))
FEATURES           = _sliding_meta["features"]
FEATURE_CATEGORIES = _sliding_meta["categories"]

# Sem3-only model (manual prediction)
model_sem3   = joblib.load(os.path.join(BASE_DIR, "model", "model_sem3.pkl"))
FEATURES_SEM3= joblib.load(os.path.join(BASE_DIR, "model", "features_sem3.pkl"))


GENDER_MAP    = {"Male": 1, "Female": 0}
ETHNICITY_MAP = {"Bumiputera Sabah/Sarawak": 0, "Chinese": 1, "Indian": 2, "Malay": 3}
EDU_MAP = {
    "Bachelor's Degree": 0, "Diploma": 1, "Master's Degree": 2,
    "No Formal Education": 3, "PhD": 4,
    "Primary School (UPSR)": 5, "Secondary School (SPM)": 6
}
METHOD_MAP = {"Group Study": 0, "Mixed": 1, "Notes": 2, "Online Videos": 3, "Textbook": 4}
YESNO_MAP  = {"No": 0, "Yes": 1}


GRADE_TABLE = [
    (80,100,4.00),(75,79,3.67),(70,74,3.33),(65,69,3.00),(60,64,2.67),
    (55,59,2.33),(50,54,2.00),(45,49,1.67),(40,44,1.33),(35,39,1.00),(0,34,0.00),
]

def get_grade_point(total: float) -> float:
    t = round(float(total))
    for lo, hi, point in GRADE_TABLE:
        if lo <= t <= hi:
            return point
    return 0.00

TOTAL_CLASSES_SEM = 42   # 3 subjects × 14 classes

# Subject pass rule: at least 50% of the carry marks (30/60) AND at least 50% of the
# final exam (20/40), and not barred (more than 5 absences). The total out of 100 only
# sets the grade; missing either 50% mark caps the grade at D.
CARRY_PASS_MARK = 30
FINAL_PASS_MARK = 20
CAPPED_GRADE    = "D"
CAPPED_POINT    = 1.67     # grade point of a D (45–49) in GRADE_TABLE


def subject_outcome(carry: float, final_exam: float, total: float, barred: bool = False):
    """(grade, grade_point, passed) for one subject. Barred counts as a final exam of 0."""
    below_half = barred or carry < CARRY_PASS_MARK or final_exam < FINAL_PASS_MARK
    grade, point = _grade_letter(total), get_grade_point(total)
    if below_half and point > CAPPED_POINT:
        grade, point = CAPPED_GRADE, CAPPED_POINT
    return grade, point, not below_half and not barred


def build_predict_features(raw: dict) -> pd.DataFrame:
    """
    Build the Sem3-only feature set from raw form inputs.
    Each subject (Math, Science, English) has its OWN carry marks —
    Quiz + Assignment are collected separately per subject, not shared.
    """
    att3  = raw["att3"]
    abs3  = raw["abs3"]
    cgpa3 = raw["sem3"]

   
    math_quiz  = raw["math_quiz"];  math_assn  = raw["math_assn"]
    sci_quiz   = raw["sci_quiz"];   sci_assn   = raw["sci_assn"]
    eng_quiz   = raw["eng_quiz"];   eng_assn   = raw["eng_assn"]

    math_carry = round(math_quiz + math_assn, 1)   
    sci_carry  = round(sci_quiz  + sci_assn,  1)   
    eng_carry  = round(eng_quiz  + eng_assn,  1)   

   
    math_final = raw["math_final"]   
    sci_final  = raw["sci_final"]    
    eng_final  = raw["eng_final"]    

   
    math_total = round(math_carry + math_final, 1)   
    sci_total  = round(sci_carry  + sci_final,  1)   
    eng_total  = round(eng_carry  + eng_final,  1)   

 
    math_abs = raw.get("math_abs3", abs3 / 3)
    sci_abs  = raw.get("sci_abs3",  abs3 / 3)
    eng_abs  = raw.get("eng_abs3",  abs3 / 3)


    total_carry = round(math_carry + sci_carry + eng_carry, 1)   # /180
    total_final = round(math_final + sci_final + eng_final, 1)   # /120
    total_marks = round(math_total + sci_total + eng_total, 1)   # /300


    barred_cnt = sum(1 for a in [math_abs, sci_abs, eng_abs] if a > 5)
    near_bar   = sum(1 for a in [math_abs, sci_abs, eng_abs] if a >= 5)

    # Grade points and pass/fail per subject 
    (_, math_gp, math_pass), (_, sci_gp, sci_pass), (_, eng_gp, eng_pass) = (
        subject_outcome(c, f, t, a > 5) for c, f, t, a in [
            (math_carry, math_final, math_total, math_abs),
            (sci_carry,  sci_final,  sci_total,  sci_abs),
            (eng_carry,  eng_final,  eng_total,  eng_abs),
        ])
    failed = [math_pass, sci_pass, eng_pass].count(False)

    d = {
        "Sem3_AttendancePct":       att3,
        "Sem3_TotalAbsences":       int(abs3),
        "Sem3_AbsRate":             round(min(abs3 / TOTAL_CLASSES_SEM, 1), 4),
        "LowAttSem3":               int(att3 < 64.3),
        "Sem3_Math_Absences":       round(math_abs),
        "Sem3_Science_Absences":    round(sci_abs),
        "Sem3_English_Absences":    round(eng_abs),
        "Sem3_NearBarCount":        near_bar,
        "Sem3_BarredCount":         barred_cnt,
        "BarredSem3":               int(barred_cnt > 0),
        "Sem3_CGPA":                cgpa3,
        "LowCGPA_Sem3":             int(cgpa3 < 2.5),
        "Sem3_Math_GradePoint":     math_gp,
        "Sem3_Science_GradePoint":  sci_gp,
        "Sem3_English_GradePoint":  eng_gp,
        "Sem3_MinGradePoint":       min(math_gp, sci_gp, eng_gp),
        "Sem3_AvgGradePoint":       round((math_gp + sci_gp + eng_gp) / 3, 3),
        "Sem3_LowSubjectCount":     sum(1 for p in [math_gp, sci_gp, eng_gp] if p < 2.0),
        "Sem3_TotalCarry":          total_carry,
        "Sem3_TotalFinal":          total_final,
        "Sem3_TotalMarks":          total_marks,
        "Sem3_Math_CarryTotal":     math_carry,
        "Sem3_Science_CarryTotal":  sci_carry,
        "Sem3_English_CarryTotal":  eng_carry,
        "Sem3_Math_FinalExam":      math_final,
        "Sem3_Science_FinalExam":   sci_final,
        "Sem3_English_FinalExam":   eng_final,
        "LowCarrySem3":             int(total_carry < 72),
        "LowFinalSem3":             int(total_final < 48),
        "Sem3_SubjectsFailed":      failed,
        "MultiFailSem3":            int(failed >= 2),
        "StudyTimeWeekly":          raw["study_hours"],
        "Gender_enc":               GENDER_MAP.get(raw["gender"], 0),
        "Ethnicity_enc":            ETHNICITY_MAP.get(raw["ethnicity"], 0),
        "ParentalEducation_enc":    EDU_MAP.get(raw["education"], 0),
        "StudyMethod_enc":          METHOD_MAP.get(raw["method"], 0),
        "Tutoring_enc":             YESNO_MAP.get(raw["tutoring"], 0),
        "Extracurricular_enc":      YESNO_MAP.get(raw["extracurricular"], 0),
        "Sports_enc":               YESNO_MAP.get(raw["sports"], 0),
        "Music_enc":                YESNO_MAP.get(raw["music"], 0),
        "Volunteering_enc":         YESNO_MAP.get(raw["volunteering"], 0),
    }
    return pd.DataFrame([d])[FEATURES_SEM3]


def manual_prediction_factors(raw: dict, risk_prob: float) -> list[dict]:
    subjects = [
        ("Math", raw["math_quiz"] + raw["math_assn"], raw["math_final"],
         raw["math_quiz"] + raw["math_assn"] + raw["math_final"], raw.get("math_abs3", 0)),
        ("Science", raw["sci_quiz"] + raw["sci_assn"], raw["sci_final"],
         raw["sci_quiz"] + raw["sci_assn"] + raw["sci_final"], raw.get("sci_abs3", 0)),
        ("English", raw["eng_quiz"] + raw["eng_assn"], raw["eng_final"],
         raw["eng_quiz"] + raw["eng_assn"] + raw["eng_final"], raw.get("eng_abs3", 0)),
    ]
    factors = []
    if risk_prob >= 0.70:
        factors.append({"level": "High", "text": f"Risk probability is {risk_prob * 100:.1f}%, above the high-risk threshold."})
    elif risk_prob >= 0.40:
        factors.append({"level": "Medium", "text": f"Risk probability is {risk_prob * 100:.1f}%, above the medium-risk threshold."})
    if raw["att3"] < 64.3:
        factors.append({"level": "High", "text": f"Semester 3 attendance is {raw['att3']:.1f}%, below the 64.3% minimum."})
    elif raw["att3"] < 75:
        factors.append({"level": "Medium", "text": f"Semester 3 attendance is only {raw['att3']:.1f}%, which reduces confidence in passing."})
    if raw["abs3"] >= 12:
        factors.append({"level": "High", "text": f"Total absences are high at {raw['abs3']}/42 classes."})
    elif raw["abs3"] >= 8:
        factors.append({"level": "Medium", "text": f"Total absences are elevated at {raw['abs3']}/42 classes."})
    if raw["sem3"] < 2.5:
        factors.append({"level": "High", "text": f"Semester 3 CGPA is {raw['sem3']:.2f}, below the 2.50 risk threshold."})
    elif raw["sem3"] < 3.0:
        factors.append({"level": "Medium", "text": f"Semester 3 CGPA is {raw['sem3']:.2f}, close to the lower performance band."})
    failed = []
    barred = []
    weak_carry = []
    weak_final = []
    for name, carry, final_exam, total, absences in subjects:
        if absences > 5:
            barred.append(f"{name} ({absences:.0f} absences)")
        if carry < CARRY_PASS_MARK:
            weak_carry.append(f"{name} ({carry:.1f}/60)")
        if final_exam < FINAL_PASS_MARK:
            weak_final.append(f"{name} ({final_exam:.1f}/40)")
        if not subject_outcome(carry, final_exam, total, absences > 5)[2]:
            failed.append(f"{name} ({total:.1f}/100)")
    if barred:
        factors.append({"level": "High", "text": "Barring risk detected in " + ", ".join(barred) + "."})
    if failed:
        factors.append({"level": "High", "text": "Failing subjects: " + ", ".join(failed) + "."})
    if weak_carry:
        factors.append({"level": "High", "text": "Carry marks below 50% (30/60) in " + ", ".join(weak_carry) + "; grade capped at D."})
    if weak_final:
        factors.append({"level": "High", "text": "Final exam below 50% (20/40) in " + ", ".join(weak_final) + "; grade capped at D."})
    if not factors:
        factors.append({"level": "Low", "text": "No major academic or attendance risk factor was detected from the submitted values."})
    return factors[:6]




def init_db():
    with app.app_context():
        db.create_all()
        ensure_schema_columns()
        admin = AdminUser.query.filter_by(username=ADMIN_USERNAME).first()
        if not admin:
            admin = AdminUser(username=ADMIN_USERNAME)
            admin.set_password(ADMIN_PASSWORD)
            db.session.add(admin)
            print(f"  Admin '{ADMIN_USERNAME}' created.")
        elif admin.check_password(LEGACY_ADMIN_PASSWORD):
            admin.set_password(ADMIN_PASSWORD)
            print(f"  Admin '{ADMIN_USERNAME}' still had the old default password; reset to ADMIN_PASSWORD.")
        ensure_default_section()
        db.session.flush()
        seed_demo_students_from_predictions()
        backfill_student_contacts()
        db.session.commit()



def get_risk_level(prob: float) -> str:
    if prob >= 0.70:   return "High Risk"
    elif prob >= 0.40: return "Medium Risk"
    return "Low Risk"


# A student with no marks and no supplied result has no prediction yet
PENDING_LABEL = "Pending"
PENDING_LEVEL = "Not Predicted"


def is_pending(pred) -> bool:
    return pred.prediction_label == PENDING_LABEL


def risk_pct(pred):
    """Risk probability as a percentage, or None while there is no prediction."""
    return None if is_pending(pred) else round(float(pred.risk_probability or 0) * 100, 1)


def avg_recorded(column):
    """Average that skips zeros: 0 means "nothing recorded yet", not a real CGPA or attendance."""
    return db.func.avg(db.func.nullif(column, 0))


def current_lecturer_id():
    return session.get("lecturer_id") if session.get("lecturer_logged_in") else None


def lecturer_sections(include_archived=False):
    lecturer_id = current_lecturer_id()
    if not lecturer_id:
        return []
    q = ClassSection.query.filter_by(lecturer_id=lecturer_id)
    if not include_archived:
        q = q.filter_by(is_archived=False)
    return q.order_by(ClassSection.section_name.asc()).all()


def get_active_section():
    sections = lecturer_sections()
    if not sections:
        return None
    active_id = session.get("active_section_id")
    section = next((s for s in sections if s.id == active_id), None)
    if not section:
        section = sections[0]
        session["active_section_id"] = section.id
    return section


def scoped_student_query():
    q = Student.query
    section_ids = [s.id for s in lecturer_sections()]
    if current_lecturer_id():
        q = q.filter(Student.section_id.in_(section_ids or [None]))
    return q


def scoped_prediction_query():
    q = Prediction.query
    section_ids = [s.id for s in lecturer_sections()]
    if current_lecturer_id():
        q = (q.join(Student, Student.student_id == Prediction.student_id)
             .filter(Student.section_id.in_(section_ids or [None])))
    return q


def staff_can_access_student(student: Student) -> bool:
    if session.get("admin_logged_in"):
        return True
    if not student or not current_lecturer_id():
        return False
    return any(section.id == student.section_id for section in lecturer_sections())


def lecturer_section_filter():
    return Student.section_id.in_([s.id for s in lecturer_sections()] or [None]) if current_lecturer_id() else true()


def detect_semester_depth(columns) -> int:
    names = [str(c) for c in columns]
    if any("Sem3" in c for c in names):
        return 3
    if any("Sem2" in c for c in names):
        return 2
    return 1


def model_confidence(sem_depth: int) -> dict:
    return {
        3: {"label": "High", "pct": 90, "based_on": "Semester 1, 2, and 3 data"},
        2: {"label": "Medium", "pct": 72, "based_on": "Semester 1 and 2 data"},
        1: {"label": "Low", "pct": 48, "based_on": "Semester 1 data only"},
    }.get(sem_depth, {"label": "Unavailable", "pct": 0, "based_on": "No semester history"})


def expected_template_columns(sem_depth=3):
    cols = [
        "StudentID", "FullName", "Email", "Age", "Gender", "Ethnicity", "ParentalEducation",
        "StudyTimeWeekly", "StudyMethod", "Tutoring", "Extracurricular",
        "Sports", "Music", "Volunteering",
    ]
    for sem in range(1, int(sem_depth) + 1):
        cols += [f"Sem{sem}_CGPA", f"Sem{sem}_AttendancePct"]
        for subject in SUBJECTS:
            cols += [
                f"Sem{sem}_{subject}_Quiz",
                f"Sem{sem}_{subject}_Assignment",
                f"Sem{sem}_{subject}_FinalExam",
                f"Sem{sem}_{subject}_Absences",
            ]
    cols += ["RiskProbability", "PredictionLabel", "RiskLevel"]
    return cols


def ensure_default_section():
    lecturer = Lecturer.query.filter_by(username=ADMIN_USERNAME).first()
    if not lecturer:
        lecturer = Lecturer(username=ADMIN_USERNAME, full_name="Default Lecturer")
        lecturer.set_password(ADMIN_PASSWORD)
        db.session.add(lecturer)
        db.session.flush()
    elif lecturer.check_password(LEGACY_ADMIN_PASSWORD):
        lecturer.set_password(ADMIN_PASSWORD)
        print(f"  Lecturer '{ADMIN_USERNAME}' still had the old default password; reset to ADMIN_PASSWORD.")
    section = ClassSection.query.filter_by(
        lecturer_id=lecturer.id, section_name="Default Section").first()
  
    if not section and Student.query.count() and not Student.query.filter(Student.section_id.is_(None)).first():
        return
    if not section:
        section = ClassSection(
            lecturer_id=lecturer.id,
            section_name="Default Section",
            current_semester=3,
            sem_depth=3,
            model_path=os.path.join(BASE_DIR, "model", "model_sem3.pkl"),
            features_path=os.path.join(BASE_DIR, "model", "features_sem3.pkl"),
        )
        db.session.add(section)
        db.session.flush()
    Student.query.filter(Student.section_id.is_(None)).update(
        {Student.section_id: section.id, Student.registration_status: "preloaded"})


def _seed_val(row, col, default=0):
    if col not in row or pd.isna(row[col]):
        return default
    return row[col]


SLIDING_PRED_CSV = os.path.join(BASE_DIR, "outputs", "predictions_sliding.csv")


def load_sliding_risk() -> dict:
    """StudentID -> Sem 4 forecast (probability, label, level) from the sliding-window model."""
    if not os.path.isfile(SLIDING_PRED_CSV):
        print(f"  Sliding-window predictions not found ({SLIDING_PRED_CSV}); "
              "using predictions.csv risk instead.")
        return {}
    df = pd.read_csv(SLIDING_PRED_CSV)
    return {str(r["StudentID"]).strip(): {"risk_probability": float(r["Sem4_risk_probability"]),
                                          "prediction_label": r["Sem4_prediction"],
                                          "risk_level": r["Sem4_risk_level"]}
            for _, r in df.iterrows()}


def seed_demo_students_from_predictions():
    if Student.query.count() > 0:
        return
    csv_path = os.path.join(BASE_DIR, "outputs", "predictions.csv")
    if not os.path.isfile(csv_path):
        print(f"  Demo seed skipped: {csv_path} not found.")
        return

    default_section = ClassSection.query.filter_by(section_name="Default Section").first()
    df = pd.read_csv(csv_path)
    df["StudentID"] = df["StudentID"].astype(str).str.strip()
    sliding = load_sliding_risk()
    imported = 0

    for _, row in df.iterrows():
        sid = str(row["StudentID"]).strip()
        if not sid or sid.lower() == "nan":
            continue

        student = Student(
            student_id=sid,
            section_id=default_section.id if default_section else None,
            registration_status="preloaded",
            full_name=_seed_val(row, "FullName", None),
            email=_seed_val(row, "Email", None),
            age=int(_seed_val(row, "Age", 20)),
            gender=_seed_val(row, "Gender", "Male"),
            ethnicity=_seed_val(row, "Ethnicity", "Malay"),
            parental_education=_seed_val(row, "ParentalEducation", "Secondary School (SPM)"),
            study_hours=float(_seed_val(row, "StudyTimeWeekly", 10)),
            study_method=_seed_val(row, "StudyMethod", "Mixed"),
            tutoring=_seed_val(row, "Tutoring", "No"),
            extracurricular=_seed_val(row, "Extracurricular", "No"),
            sports=_seed_val(row, "Sports", "No"),
            music=_seed_val(row, "Music", "No"),
            volunteering=_seed_val(row, "Volunteering", "No"),
        )
        db.session.add(student)

        db.session.add(Prediction(
            student_id=sid,
            sem1_cgpa=float(_seed_val(row, "Sem1_CGPA", 0)),
            sem2_cgpa=float(_seed_val(row, "Sem2_CGPA", 0)),
            sem3_cgpa=float(_seed_val(row, "Sem3_CGPA", 0)),
            avg_cgpa=float(_seed_val(row, "AvgCGPA", 0)),
            sem1_att=float(_seed_val(row, "Sem1_AttendancePct", 0)),
            sem2_att=float(_seed_val(row, "Sem2_AttendancePct", 0)),
            sem3_att=float(_seed_val(row, "Sem3_AttendancePct", 0)),
            overall_att=float(_seed_val(row, "OverallAttendancePct", 0)),
            att_trend=float(_seed_val(row, "AttendanceTrend", 0)),
            sem1_barred=int(_seed_val(row, "Sem1_BarredCount", 0)),
            sem2_barred=int(_seed_val(row, "Sem2_BarredCount", 0)),
            sem3_barred=int(_seed_val(row, "Sem3_BarredCount", 0)),
            total_barred=int(_seed_val(row, "TotalBarredCount", 0)),
            total_failed=int(_seed_val(row, "TotalSubjectsFailed", 0)),
            **sliding.get(sid, {
                "risk_probability": float(_seed_val(row, "risk_probability", 0)),
                "prediction_label": _seed_val(row, "prediction_label", "Safe"),
                "risk_level": _seed_val(row, "risk_level", "Low Risk"),
            }),
        ))

        for sem_n, sem_name in ((1, "Sem1"), (2, "Sem2"), (3, "Sem3")):
            for subj in SUBJECTS:
                db.session.add(Assessment(
                    student_id=sid,
                    semester=sem_n,
                    subject=subj,
                    quiz=float(_seed_val(row, f"{sem_name}_{subj}_Quiz", 0)),
                    assignment=float(_seed_val(row, f"{sem_name}_{subj}_Assignment", 0)),
                    carry_total=float(_seed_val(row, f"{sem_name}_{subj}_CarryTotal", 0)),
                    final_exam=float(_seed_val(row, f"{sem_name}_{subj}_FinalExam", 0)),
                    total=float(_seed_val(row, f"{sem_name}_{subj}_Total", 0)),
                    grade=_seed_val(row, f"{sem_name}_{subj}_Grade", "-"),
                    grade_point=float(_seed_val(row, f"{sem_name}_{subj}_GradePoint", 0)),
                    pass_fail=_seed_val(row, f"{sem_name}_{subj}_PassFail", "-"),
                ))
                barred_val = _seed_val(row, f"{sem_name}_{subj}_Barred", "No")
                db.session.add(AttendanceRecord(
                    student_id=sid,
                    semester=sem_n,
                    subject=subj,
                    absences=int(_seed_val(row, f"{sem_name}_{subj}_Absences", 0)),
                    attendance=float(_seed_val(row, f"{sem_name}_{subj}_Attendance", 0)),
                    barred=(barred_val == "Yes"),
                ))

        imported += 1
        if imported % 100 == 0:
            db.session.commit()

    db.session.commit()
    print(f"  Demo seed imported {imported} students from outputs/predictions.csv.")


PLACEHOLDER_EMAIL_DOMAIN = "@student.edupredict.test"


def backfill_student_contacts():
    
    needs_fill = db.or_(Student.full_name.is_(None), Student.email.is_(None),
                        Student.email.like(f"%{PLACEHOLDER_EMAIL_DOMAIN}"))
    if not Student.query.filter(needs_fill).first():
        return
    csv_path = os.path.join(BASE_DIR, "outputs", "predictions.csv")
    if not os.path.isfile(csv_path):
        return
    df = pd.read_csv(csv_path)
    if "FullName" not in df.columns:
        return
    rows = {str(r["StudentID"]).strip(): r for _, r in df.iterrows()}
    used = {e for (e,) in db.session.query(Student.email).filter(Student.email.isnot(None))}
    filled = 0
    for student in Student.query.filter(needs_fill).all():
        row = rows.get(student.student_id)
        if row is None:
            continue
        changed = False
        if not student.full_name and _seed_val(row, "FullName", None):
            student.full_name = _seed_val(row, "FullName", None)
            changed = True
        email = _seed_val(row, "Email", None)
        replaceable = not student.email or student.email.endswith(PLACEHOLDER_EMAIL_DOMAIN)
        if email and replaceable and email != student.email and email not in used:
            used.discard(student.email)
            student.email = email
            used.add(email)
            changed = True
        filled += changed
    if filled:
        print(f"  Backfilled name/email for {filled} students.")


SCHEMA_ADDITIONS = {
    "students": {
        "section_id": "INTEGER",
        "full_name": "VARCHAR(100)",
        "email": "VARCHAR(120)",
        "password_hash": "VARCHAR(255)",
        "registration_status": "VARCHAR(20) DEFAULT 'pending'",
    },
    "lecturers": {
        "is_active": "BOOLEAN DEFAULT TRUE",
    },
    "risk_notifications": {
       
        "status": "VARCHAR(20) DEFAULT 'not_sent'",
        "sent_at": "TIMESTAMP",
    },
    "live_predictions": {
        "lecturer_id": "INTEGER",
        "section_id": "INTEGER",
    },
}


def ensure_schema_columns():
    
    inspector = inspect(db.engine)
    with db.engine.begin() as conn:
        for table, additions in SCHEMA_ADDITIONS.items():
            if not inspector.has_table(table):
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, ddl in additions.items():
                if name not in existing:
                    conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def make_section_classifier():
    if XGBOOST_AVAILABLE:
        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        ), "XGBoost"
    return GradientBoostingClassifier(random_state=42), "GradientBoosting fallback"


class TrainingSkipped(ValueError):
    """The file is fine to import but cannot train a section model."""


LABEL_KEYS = ("PredictionLabel", "Prediction", "prediction_label", "at_risk", "AtRisk")


def parse_label(raw):
    """'At-Risk' or 'Safe' from a spreadsheet value, or None when it is blank or not recognised."""
    text = "" if raw is None else str(raw).strip().lower()
    if text in ("at-risk", "at risk", "atrisk", "1", "1.0", "true", "yes"):
        return "At-Risk"
    if text in ("safe", "0", "0.0", "false", "no"):
        return "Safe"
    return None


def prepare_training_frame(df: pd.DataFrame, sem_depth: int):
    df = df.copy()
    target_col = next((c for c in LABEL_KEYS if c in df.columns), None)
    labels = df[target_col].map(parse_label) if target_col else pd.Series(dtype=object)
    if labels.nunique() < 2:
        raise TrainingSkipped("it needs both Safe and At-Risk examples in PredictionLabel")
    # Rows without a known result are imported but cannot teach the model anything
    df = df[labels.notna()]
    y = (labels[labels.notna()] == "At-Risk").astype(int)
    blocked = {*LABEL_KEYS, "RiskLevel", "RiskProbability", "risk_probability", "student_id", "StudentID", "Student_ID", "id",
               *NAME_KEYS, *EMAIL_KEYS}
    feature_df = df.drop(columns=[c for c in blocked if c in df.columns], errors="ignore")
    feature_df = feature_df[[c for c in feature_df.columns if f"Sem{sem_depth + 1}" not in str(c)]]
    feature_df = pd.get_dummies(feature_df, dummy_na=True)
    feature_df = feature_df.apply(pd.to_numeric, errors="coerce").fillna(0)
    if feature_df.empty:
        raise TrainingSkipped("it has no columns to learn from")
    return feature_df, y


def train_model_for_section(csv_path: str, section: ClassSection):
    df = pd.read_csv(csv_path)
    sem_depth = detect_semester_depth(df.columns)
    X, y = prepare_training_frame(df, sem_depth)
    clf, model_name = make_section_classifier()
    clf.fit(X, y)
    safe_section = secure_filename(section.section_name) or f"section_{section.id}"
    stem = f"model_section_{section.id}_{safe_section}_sem{sem_depth}"
    model_path = os.path.join(SECTION_MODEL_DIR, f"{stem}.pkl")
    features_path = os.path.join(SECTION_MODEL_DIR, f"{stem}_features.pkl")
    joblib.dump(clf, model_path)
    joblib.dump(list(X.columns), features_path)
    section.sem_depth = sem_depth
    section.model_path = model_path
    section.features_path = features_path
    section.updated_at = datetime.utcnow()
    return model_name


SUBJECTS = ["Math", "Science", "English"]


def build_dashboard_stats(student_q, pred_q):
    total   = student_q.count()
    at_risk = pred_q.filter(Prediction.prediction_label == "At-Risk").count()
    safe    = pred_q.filter(Prediction.prediction_label == "Safe").count()
    high    = pred_q.filter(Prediction.risk_level == "High Risk").count()
    medium  = pred_q.filter(Prediction.risk_level == "Medium Risk").count()
    low     = pred_q.filter(Prediction.risk_level == "Low Risk").count()
    predicted = at_risk + safe
    avg_c   = pred_q.with_entities(avg_recorded(Prediction.avg_cgpa)).scalar()    or 0
    avg_a   = pred_q.with_entities(avg_recorded(Prediction.overall_att)).scalar() or 0
    return {
        "total":          total,
        "at_risk":        at_risk,
        "safe":           safe,
        "pending":        pred_q.filter(Prediction.prediction_label == PENDING_LABEL).count(),
        "at_risk_pct":    round(at_risk / predicted * 100, 1) if predicted else 0,
        "safe_pct":       round(safe    / predicted * 100, 1) if predicted else 0,
        "avg_cgpa":       round(float(avg_c), 2),
        "avg_attendance": round(float(avg_a), 1),
        "high_risk":      high,
        "medium_risk":    medium,
        "low_risk":       low,
        "student_id_range": student_id_range(),
    }


def student_id_range() -> dict:
    """Lowest and highest numeric student ID in the whole database: IDs are unique across all sections."""
    ids = [int(sid) for (sid,) in db.session.query(Student.student_id).all() if str(sid).isdigit()]
    return {"min": min(ids) if ids else 1001, "max": max(ids) if ids else 1001}


def build_student_dict(student: Student, pred: Prediction) -> dict:
    """Build context dict for dashboard.html from ORM objects.
    NOTE: local dict is named sem_data (not assessment) to avoid
    shadowing the Assessment model class imported above.
    """
    SUBJECTS = ["Math", "Science", "English"]
    SEMS     = ["Sem1", "Sem2", "Sem3"]

    sem_data = {}
    for sem in SEMS:
        sem_n    = int(sem[-1])
        cgpa_val = getattr(pred, f"sem{sem_n}_cgpa", 0) or 0
        sem_data[sem] = {
            "cgpa":           round(float(cgpa_val), 2),
            "subjects":       [],
            "subjects_failed": 0,
            "barred_count":   0,
            "total_absences": 0,
            "attendance_pct": round(float(getattr(pred, f"sem{sem_n}_att", 0) or 0), 1),
            "total_carry":    0.0,
            "total_final":    0.0,
            "total_marks":    0.0,
        }
        for subj in SUBJECTS:
            a   = Assessment.query.filter_by(
                      student_id=student.student_id,
                      semester=sem_n, subject=subj).first()
            att = AttendanceRecord.query.filter_by(
                      student_id=student.student_id,
                      semester=sem_n, subject=subj).first()

            subj_data = {
                "name":       subj,
                "absences":   att.absences if att else 0,
                "attendance": round(float(att.attendance or 0), 1) if att else 0,
                "barred":     "Yes" if (att and att.barred) else "No",
                "quiz":       round(float(a.quiz        or 0), 1)  if a else 0,
                "assignment": round(float(a.assignment  or 0), 1)  if a else 0,
                "carry":      round(float(a.carry_total or 0), 1)  if a else 0,
                "final":      round(float(a.final_exam  or 0), 1)  if a else 0,
                "total":      round(float(a.total       or 0), 1)  if a else 0,
                "grade":      a.grade                              if a else "—",
                "point":      round(float(a.grade_point or 0), 2)  if a else 0,
                "status":     a.pass_fail                          if a else "—",
            }
            sem_data[sem]["subjects"].append(subj_data)

            if a   and a.pass_fail == "Fail": sem_data[sem]["subjects_failed"] += 1
            if att and att.barred:            sem_data[sem]["barred_count"]    += 1
            if att:                           sem_data[sem]["total_absences"]  += att.absences or 0
            if a:
                sem_data[sem]["total_carry"] += a.carry_total or 0
                sem_data[sem]["total_final"] += a.final_exam  or 0
                sem_data[sem]["total_marks"] += a.total       or 0
        sem_data[sem]["total_carry"] = round(float(sem_data[sem]["total_carry"]), 1)
        sem_data[sem]["total_final"] = round(float(sem_data[sem]["total_final"]), 1)
        sem_data[sem]["total_marks"] = round(float(sem_data[sem]["total_marks"]), 1)

    return {
        "id":              student.student_id,
        "name":            student.full_name or "",
        "age":             student.age or 0,
        "gender":          student.gender            or "—",
        "ethnicity":       student.ethnicity          or "—",
        "education":       student.parental_education or "—",
        "sem1_attendance": round(float(pred.sem1_att   or 0), 1),
        "sem2_attendance": round(float(pred.sem2_att   or 0), 1),
        "sem3_attendance": round(float(pred.sem3_att   or 0), 1),
        "overall_att":     round(float(pred.overall_att or 0), 1),
        "att_trend":       round(float(pred.att_trend  or 0), 1),
        "sem1_absences":   sem_data["Sem1"]["total_absences"],
        "sem2_absences":   sem_data["Sem2"]["total_absences"],
        "sem3_absences":   sem_data["Sem3"]["total_absences"],
        "classes_per_sem": TOTAL_CLASSES_SEM,
        "total_barred":    pred.total_barred or 0,
        "study_hours":     round(float(student.study_hours or 0), 1),
        "study_method":    student.study_method    or "—",
        "tutoring":        student.tutoring         or "—",
        "extracurricular": student.extracurricular  or "—",
        "sports":          student.sports           or "—",
        "music":           student.music            or "—",
        "volunteering":    student.volunteering      or "—",
        "sem1_cgpa":       round(float(pred.sem1_cgpa or 0), 2),
        "sem2_cgpa":       round(float(pred.sem2_cgpa or 0), 2),
        "sem3_cgpa":       round(float(pred.sem3_cgpa or 0), 2),
        "avg_cgpa":        round(float(pred.avg_cgpa  or 0), 2),
        "total_failed":    pred.total_failed or 0,
        "prediction":      pred.prediction_label,
        "pending":         is_pending(pred),
        # No marks or CGPA at all: the dashboard shows a notice instead of zeros
        "no_results":      is_pending(pred) and not any((pred.sem1_cgpa, pred.sem2_cgpa, pred.sem3_cgpa, pred.avg_cgpa)),
        "risk_prob":       risk_pct(pred),
        "risk_level":      pred.risk_level,
        "assessment":      sem_data,
        "risk_factors":    [] if is_pending(pred) else build_risk_factors(sem_data, pred),
        "cgpa_trend": [
            {"sem": "Sem 1", "cgpa": round(float(pred.sem1_cgpa or 0), 2)},
            {"sem": "Sem 2", "cgpa": round(float(pred.sem2_cgpa or 0), 2)},
            {"sem": "Sem 3", "cgpa": round(float(pred.sem3_cgpa or 0), 2)},
        ],
    }



def build_risk_factors(sem_data: dict, pred) -> list[dict]:

    latest = sem_data["Sem3"]
    cgpa = round(float(pred.sem3_cgpa or 0), 2)
    factors = []
    if cgpa < 2.5:
        factors.append(("high", f"Sem 3 CGPA below 2.5 threshold ({cgpa:.2f})"))
    if latest["attendance_pct"] < 64.3:
        factors.append(("high", f"Low Sem 3 attendance ({latest['attendance_pct']}%) — below IIUM 64.3% threshold"))
    if latest["barred_count"] > 0:
        n = latest["barred_count"]
        factors.append(("high", f"Barred from Sem 3 finals in {n} subject{'s' if n > 1 else ''} (> 5 absences)"))
    if latest["subjects_failed"] >= 2:
        factors.append(("high", f"Failed {latest['subjects_failed']} subjects in Sem 3"))
    if latest["total_carry"] < 72:
        factors.append(("high", f"Sem 3 carry marks below 72/180 ({latest['total_carry']})"))
    if float(pred.att_trend or 0) < -10:
        factors.append(("high", f"Attendance declining ({round(float(pred.att_trend), 1)}% drop Sem 1→3)"))

   
    low_cgpa = [f"Sem {n}" for n in (1, 2) if float(getattr(pred, f"sem{n}_cgpa") or 0) < 2.5]
    if low_cgpa:
        factors.append(("history", f"Earlier CGPA below 2.5 in {' and '.join(low_cgpa)}"))
    earlier_failed = sum(sem_data[f"Sem{n}"]["subjects_failed"] for n in (1, 2))
    if earlier_failed:
        factors.append(("history", f"{earlier_failed} subject{'s' if earlier_failed > 1 else ''} failed in Sem 1–2"))
    earlier_barred = sum(sem_data[f"Sem{n}"]["barred_count"] for n in (1, 2))
    if earlier_barred:
        factors.append(("history", f"Barred in {earlier_barred} subject{'s' if earlier_barred > 1 else ''} in Sem 1–2"))
    return [{"level": level, "text": text} for level, text in factors]


#  AUTH DECORATOR
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        # Rule 1: any active student session = go home, no admin access ever
        if session.get("student_id"):
            return redirect(url_for("home"))
        if not session.get("admin_logged_in") and not session.get("lecturer_logged_in"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


@app.before_request
def enforce_active_lecturer():
    # A lecturer deactivated by the admin is signed out on their next request
    lecturer_id = current_lecturer_id()
    if lecturer_id:
        lecturer = db.session.get(Lecturer, lecturer_id)
        if not lecturer or not lecturer.is_active:
            session.clear()
            if request.path.startswith("/api/"):
                return jsonify({"success": False, "error": "Your account has been deactivated."}), 403
            return redirect(url_for("lecturer_login"))


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get("student_id"):
            return redirect(url_for("home"))
        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


def lecturer_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get("student_id"):
            return redirect(url_for("home"))
        if not session.get("lecturer_logged_in"):
            return redirect(url_for("lecturer_login"))
        return f(*args, **kwargs)
    return decorated



#  AUTH ROUTES
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    # Students cannot access admin login at all
    if session.get("student_id"):
        return redirect(url_for("home"))

    if request.method == "GET":
        session.pop("admin_logged_in", None)
        session.pop("admin_user", None)
        session.pop("lecturer_logged_in", None)
        session.pop("lecturer_id", None)
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        admin    = AdminUser.query.filter_by(username=username).first()
        if admin and admin.check_password(password):
            session.clear()                        # wipe everything first
            session["admin_logged_in"] = True
            session["admin_user"]      = username
            return redirect(url_for("admin"))
        error = "Invalid username or password. Please try again."
    return render_template("admin_login.html", error=error, login_role="admin")


@app.route("/lecturer/login", methods=["GET", "POST"])
def lecturer_login():
    if session.get("student_id"):
        return redirect(url_for("home"))
    if request.method == "GET":
        session.pop("admin_logged_in", None)
        session.pop("admin_user", None)
        session.pop("lecturer_logged_in", None)
        session.pop("lecturer_id", None)
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        lecturer = Lecturer.query.filter_by(username=username).first()
        if not lecturer or not lecturer.check_password(password):
            error = "Invalid lecturer username or password. Please try again."
        elif not lecturer.is_active:
            error = "This lecturer account has been deactivated. Please contact the administrator."
        else:
            session.clear()
            session["lecturer_logged_in"] = True
            session["lecturer_id"] = lecturer.id
            session["lecturer_user"] = username
            return redirect(url_for("lecturer_dashboard"))
    return render_template("admin_login.html", error=error, login_role="lecturer")


@app.route("/admin/logout")
def admin_logout():
    session.clear()
    return redirect(url_for("admin_login"))


@app.route("/lecturer/logout")
def lecturer_logout():
    session.clear()
    return redirect(url_for("lecturer_login"))


@app.route("/student/logout")
def student_logout():
    session.pop("student_id", None)
    return redirect(url_for("home"))



#  STUDENT ROUTES
@app.route("/", methods=["GET", "POST"])
def home():
    session.pop("student_id", None)
    session.pop("admin_logged_in", None)   # prevent admin session persisting to home
    session.pop("admin_user", None)
    session.pop("lecturer_id", None)
    session.pop("lecturer_logged_in", None)
    session.pop("lecturer_user", None)
    error = None
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        password = request.form.get("password", "")
        if not DEMO_STUDENT_PASSWORD:
            error = "Student login is not configured. Please contact the administrator."
        elif not student_id or not password:
            error = "Please enter your Student ID and password."
        else:
            student = Student.query.filter_by(student_id=student_id).first()
            password_ok = secrets.compare_digest(password.encode(), DEMO_STUDENT_PASSWORD.encode())
            if not student or not password_ok:
                error = "Incorrect Student ID or password. Please check and try again."
            else:
                session["student_id"] = student_id
                return redirect(url_for("dashboard", student_id=student_id))
    return render_template("index.html", error=error)


@app.route("/dashboard/<student_id>")
def dashboard(student_id):
    student_id = str(student_id).strip()

    if session.get("student_id") and session["student_id"] != student_id:
        if not session.get("admin_logged_in"):
            return redirect(url_for("home"))

    if not session.get("student_id") and not session.get("admin_logged_in") and not session.get("lecturer_logged_in"):
        return redirect(url_for("home"))

    student = Student.query.filter_by(student_id=student_id).first()
    pred    = Prediction.query.filter_by(student_id=student_id).first()
    if not student or not pred:
        return redirect(url_for("home"))
    if session.get("lecturer_logged_in") and not staff_can_access_student(student):
        abort(403)

    return render_template("dashboard.html", student=build_student_dict(student, pred))


#  AI CHAT: Gemini-powered advisor
@app.route("/api/chat", methods=["POST"])
def chat():

    if not session.get("student_id") and not session.get("admin_logged_in"):
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()
    student_id  = data.get("student_id")
    user_message = data.get("message", "").strip()
    history      = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Security: students can only query their own data
    if session.get("student_id") and session.get("student_id") != student_id:
        return jsonify({"error": "Unauthorized"}), 403

    # Fetch from DB
    student     = Student.query.filter_by(student_id=student_id).first()
    prediction  = Prediction.query.filter_by(student_id=student_id).first()
    assessments = Assessment.query.filter_by(student_id=student_id).order_by(
                    Assessment.semester, Assessment.subject).all()
    attendance  = AttendanceRecord.query.filter_by(student_id=student_id).order_by(
                    AttendanceRecord.semester, AttendanceRecord.subject).all()

    if not student:
        return jsonify({"error": "Student not found"}), 404

    
    lines = [
        f"Student ID: {student.student_id}",
        f"Gender: {student.gender or 'N/A'}",
        f"Ethnicity: {student.ethnicity or 'N/A'}",
        f"Parental Education: {student.parental_education or 'N/A'}",
        f"Study Hours/Week: {student.study_hours or 'N/A'}",
        f"Study Method: {student.study_method or 'N/A'}",
        f"Tutoring: {student.tutoring or 'N/A'}",
    ]
    if prediction and is_pending(prediction):
        lines.append("Risk prediction: none yet, because no marks have been entered. "
                     "Do not guess a risk level, CGPA or grades.")
    elif prediction:
        lines += [
            f"Avg CGPA (Sem1-3): {prediction.avg_cgpa:.2f}",
            f"Risk Level: {prediction.risk_level}",
            f"Risk Probability: {prediction.risk_probability:.1%}",
            f"Sem1 CGPA: {prediction.sem1_cgpa:.2f}  Sem2 CGPA: {prediction.sem2_cgpa:.2f}  Sem3 CGPA: {prediction.sem3_cgpa:.2f}",
        ]
    lines.append("\n=== Assessment Records ===")
    for a in assessments:
        lines.append(
            f"Sem{a.semester} {a.subject}: Quiz={a.quiz}/20, Assn={a.assignment}/40, "
            f"Carry={a.carry_total}/60, Final={a.final_exam}/40, Total={a.total}/100, "
            f"Grade={a.grade}, GPA={a.grade_point}, {a.pass_fail or 'N/A'}"
        )
    lines.append("\n=== Attendance Records ===")
    for att in attendance:
        lines.append(
            f"Sem{att.semester} {att.subject}: Absences={att.absences}/14, "
            f"Attendance={att.attendance:.1f}%, "
            f"Barred={'YES' if att.barred else 'No'}"
        )

    # One line per subject with every semester's grade, so the advisor quotes the
    # real history instead of generalising from the separate rows above
    barred_in = {(att.semester, att.subject) for att in attendance if att.barred}
    history_by_subject = {}
    for a in assessments:
        note = ", barred" if (a.semester, a.subject) in barred_in else ""
        history_by_subject.setdefault(a.subject, []).append(
            f"Sem{a.semester} {a.grade or 'N/A'} ({float(a.grade_point or 0):.2f}, {a.pass_fail or 'N/A'}{note})")
    if history_by_subject:
        lines.append("\n=== Grade History by Subject ===")
        for subject, grades in history_by_subject.items():
            lines.append(f"{subject}: " + " -> ".join(grades))

    student_context = "\n".join(lines)

    system_prompt = f"""You are EduPredict AI, a warm and supportive academic advisor for students at IIUM (International Islamic University Malaysia).
You have been given this student's complete academic record. Always base your advice on their ACTUAL data — never give generic responses.

{student_context}

IIUM ACADEMIC RULES:
- Each semester has 14 classes per subject. Maximum allowed absences = 5.
- More than 5 absences (6 or more) = BARRED from final exam = 0 marks = automatic FAIL.
- So a student must attend at least 9 of 14 classes (64.3%) in every subject. 9/14 is enough; 8/14 is barred.
- At-risk criteria: Avg CGPA < 2.50, OR any subject barred, OR attendance < 64.3%, OR 2+ subjects failed.
- CGPA per semester = average of 3 subject grade points. Overall = (Sem1+Sem2+Sem3)/3.
- Grade scale: 80-100=A/4.00, 
               75-79=A-/3.67, 
               70-74=B+/3.33, 
               65-69=B/3.00, 
               60-64=B-/2.67,
               55-59=C+/2.33, 
               50-54=C/2.00, 
               45-49=D/1.67, 
               40-44=D-/1.33, 
               35-39=E/1.00, 
               0-34=F/0.00.
- To pass a subject: need at least 30/60 carry AND at least 20/40 final, and not be barred.
  The total out of 100 only sets the grade. Missing 30/60 carry or 20/40 final means FAIL and
  caps the grade at D/1.67, even when the total is 50 or more (e.g. total 52.6 with final 14.9 = D, Fail).

YOUR BEHAVIOUR:
- Be specific: always reference the student's actual scores and subjects by name.
- Quote grades, marks and pass/fail exactly as recorded for each semester. Use the Grade History
  by Subject lines; never summarise grades as "consistently" or "always" unless every semester matches.
- Be encouraging but honest — if they are at serious risk, say so clearly but constructively.
- Give numbered, actionable steps when making recommendations.
- Keep responses under 200 words unless the student asks for more detail.
- You can do simple maths (e.g. "what final score do I need to pass?").
- Do NOT discuss other students' data or system internals."""

    try:
        if not GEMINI_ENABLED:
            return jsonify({"error": "AI chat is not configured. Add GEMINI_API_KEY to your .env file."}), 503

       
        gemini_history = []
        for msg in history[-10:]:
            gemini_history.append({
                "role": "user" if msg["role"] == "user" else "model",
                "parts": [{"text": msg["content"]}]
            })

        chat_session = gemini_client.chats.create(
            model=GEMINI_MODEL,
            config=genai_types.GenerateContentConfig(system_instruction=system_prompt),
            history=gemini_history,
        )
        response = chat_session.send_message(user_message)
        return jsonify({"reply": response.text})

    except Exception as e:
        err = str(e)
        print(f"  [Gemini Error] {err}")   # shows in terminal for debugging
        if "API_KEY" in err or "credentials" in err.lower() or "invalid" in err.lower() or "key" in err.lower():
            return jsonify({"error": "Invalid Gemini API key. Please check your .env file and restart the server."}), 500
        if "quota" in err.lower() or "429" in err or "rate" in err.lower():
            return jsonify({"error": "Free quota reached. Try again in a minute or tomorrow."}), 429
        if "not found" in err.lower() or "404" in err:
            return jsonify({"error": "Gemini model not available. The API may have changed."}), 500
        return jsonify({"error": f"AI error: {err}"}), 500




@app.route("/admin")
@admin_required
def admin():
    stats = build_dashboard_stats(Student.query, Prediction.query)
    return render_template("admin.html", stats=stats,
                           sections=[],
                           section_options=_admin_section_options(),
                           active_section=None,
                           xgboost_available=XGBOOST_AVAILABLE,
                           is_lecturer=False,
                           dashboard_title="Admin Dashboard",
                           logout_url=url_for("admin_logout"))


@app.route("/lecturer")
@app.route("/lecturer/dashboard")
@lecturer_required
def lecturer_dashboard():
    stats = build_dashboard_stats(scoped_student_query(), scoped_prediction_query())
    return render_template("admin.html", stats=stats,
                           sections=lecturer_sections(),
                           active_section=get_active_section(),
                           xgboost_available=XGBOOST_AVAILABLE,
                           is_lecturer=True,
                           dashboard_title="Lecturer Dashboard",
                           logout_url=url_for("lecturer_logout"))



#  ADMIN — ADD / DELETE STUDENT
def _clean_text(data, key, default=""):
    value = data.get(key)
    if not _has_value(data, key):   
        return default
    return str(value).strip()


def _clean_int(data, key, default=0):
    value = data.get(key)
    if not _has_value(data, key):   
        return default
    return int(float(value))


def _clean_float(data, key, default=0.0):
    value = data.get(key)
    if not _has_value(data, key):   
        return default
    return float(value)


GRADE_LETTERS = ["A", "A-", "B+", "B", "B-", "C+", "C", "D", "D-", "E", "F"]   


def _grade_letter(total):
    t = round(float(total))
    for (lo, hi, _), letter in zip(GRADE_TABLE, GRADE_LETTERS):
        if lo <= t <= hi:
            return letter
    return "F"


#  AUTO-CALCULATED ACADEMIC SUMMARY
CLASSES_PER_SUBJECT  = 14
MAX_ABSENCES_ALLOWED = 5      # the 6th absence bars the student from the final exam
CGPA_FLOOR           = 1.50   # semester CGPAs in the dataset never go below this
MARK_FIELDS          = ("Quiz", "Assignment", "FinalExam", "Absences")
MARK_LIMITS          = {"Quiz": 20, "Assignment": 40, "FinalExam": 40, "Absences": CLASSES_PER_SUBJECT}
MARK_LABELS          = {"Quiz": "quiz", "Assignment": "assignment",
                        "FinalExam": "final exam", "Absences": "absences"}


class MarkError(ValueError):
    """A mark or absence count that is not a number or is outside its allowed range."""


def _has_value(data, key):
    raw = data.get(key)
    return raw is not None and not (isinstance(raw, float) and pd.isna(raw)) and str(raw).strip() != ""


def _mark(data, key):
    """The value of a Sem<n>_<Subject>_<Field> entry, checked against its range; blank counts as 0."""
    if not _has_value(data, key):
        return 0.0
    _, subject, field = key.split("_", 2)
    label = f"Semester {key[3]} {subject} {MARK_LABELS[field]}"
    limit = MARK_LIMITS[field]
    try:
        value = float(data[key])
    except (TypeError, ValueError):
        raise MarkError(f"{label} must be a number (got '{data[key]}').") from None
    if not 0 <= value <= limit:
        raise MarkError(f"{label} must be between 0 and {limit} (got {value:g}).")
    if field == "Absences" and not value.is_integer():
        raise MarkError(f"{label} must be a whole number (got {value:g}).")
    return value


def semesters_with_marks(data):
    """Semesters for which at least one mark or absence count was entered."""
    return [sem for sem in (1, 2, 3)
            if any(_has_value(data, f"Sem{sem}_{subj}_{f}") for subj in SUBJECTS for f in MARK_FIELDS)]


def derive_academic_summary(data) -> dict:
    """Subject results plus semester and overall summaries, worked out from raw marks and absences."""
    sems = semesters_with_marks(data)
    subjects, summary = {}, {}
    for sem in sems:
        points, sem_absences, sem_failed, sem_barred = [], 0, 0, 0
        for subject in SUBJECTS:
            prefix = f"Sem{sem}_{subject}"
            absences = int(_mark(data, f"{prefix}_Absences"))
            barred = absences > MAX_ABSENCES_ALLOWED
            quiz = _mark(data, f"{prefix}_Quiz")
            assignment = _mark(data, f"{prefix}_Assignment")
            final_exam = _mark(data, f"{prefix}_FinalExam")
            if barred:
                final_exam = 0.0

            carry_total = round(quiz + assignment, 1)
            total = round(carry_total + final_exam, 1)
            grade, point, passed = subject_outcome(carry_total, final_exam, total, barred)
            subjects[(sem, subject)] = {
                "quiz": quiz, "assignment": assignment, "carry_total": carry_total,
                "final_exam": final_exam, "total": total,
                "grade": grade, "grade_point": point,
                "passed": passed, "absences": absences, "barred": barred,
                "attendance": round((CLASSES_PER_SUBJECT - absences) / CLASSES_PER_SUBJECT * 100, 1),
            }
            points.append(point)
            sem_absences += absences
            sem_failed += 0 if passed else 1
            sem_barred += 1 if barred else 0
        summary[f"Sem{sem}_CGPA"] = round(min(4.0, max(CGPA_FLOOR, sum(points) / len(points))), 2)
        summary[f"Sem{sem}_AttendancePct"] = round(
            (TOTAL_CLASSES_SEM - sem_absences) / TOTAL_CLASSES_SEM * 100, 1)
        summary[f"Sem{sem}_TotalAbsences"] = sem_absences
        summary[f"Sem{sem}_BarredSubjects"] = sem_barred
        summary[f"Sem{sem}_SubjectsFailed"] = sem_failed
    if sems:
        total_absences = sum(summary[f"Sem{s}_TotalAbsences"] for s in sems)
        all_classes = TOTAL_CLASSES_SEM * len(sems)
        summary["AvgCGPA"] = round(sum(summary[f"Sem{s}_CGPA"] for s in sems) / len(sems), 2)
        summary["OverallAttendancePct"] = round((all_classes - total_absences) / all_classes * 100, 1)
        summary["AttendanceTrend"] = round(
            summary[f"Sem{sems[-1]}_AttendancePct"] - summary[f"Sem{sems[0]}_AttendancePct"], 1)
        summary["TotalBarredSubjects"] = sum(summary[f"Sem{s}_BarredSubjects"] for s in sems)
        summary["TotalFailedSubjects"] = sum(summary[f"Sem{s}_SubjectsFailed"] for s in sems)
    return {"semesters": sems, "subjects": subjects, "summary": summary}


def fill_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    # A column of whole numbers cannot take a calculated value such as 3.67
    for col in (f"Sem{sem}_{part}" for sem in (1, 2, 3) for part in ("CGPA", "AttendancePct")):
        if col in df.columns:
            df[col] = df[col].astype(object)
    for idx, row in df.iterrows():
        row_dict = {str(k).strip(): v for k, v in row.to_dict().items()}
        try:
            summary = derive_academic_summary(row_dict)["summary"]
        except MarkError as e:
            raise MarkError(f"{_row_label(row_dict, idx)}: {e}") from None
        for sem in range(1, 4):
            for col in (f"Sem{sem}_CGPA", f"Sem{sem}_AttendancePct"):
                if col in summary:
                    df.loc[idx, col] = summary[col]
    return df


#  MODEL SCORING FOR STORED STUDENTS
FORM_SUBJECT_KEYS = {"Math": "math", "Science": "sci", "English": "eng"}
PROFILE_COLUMNS   = {"Gender": "gender", "Ethnicity": "ethnicity", "ParentalEducation": "parental_education",
                     "StudyMethod": "study_method", "Tutoring": "tutoring", "Extracurricular": "extracurricular",
                     "Sports": "sports", "Music": "music", "Volunteering": "volunteering"}


def semester_raw(derived, sem) -> dict:
    """One semester's results in the shape build_predict_features (the single-semester model) takes."""
    summary = derived["summary"]
    raw = {"att3": summary[f"Sem{sem}_AttendancePct"],
           "abs3": summary[f"Sem{sem}_TotalAbsences"],
           "sem3": summary[f"Sem{sem}_CGPA"]}
    for subject, key in FORM_SUBJECT_KEYS.items():
        result = derived["subjects"][(sem, subject)]
        raw.update({f"{key}_quiz": result["quiz"], f"{key}_assn": result["assignment"],
                    f"{key}_final": result["final_exam"], f"{key}_abs3": result["absences"]})
    return raw


def _window_semester(derived, sem) -> dict:
    """One semester's columns as train_model.py builds them for the sliding window."""
    summary = derived["summary"]
    results = {s: derived["subjects"][(sem, s)] for s in SUBJECTS}
    stats = {
        "AttendancePct":  summary[f"Sem{sem}_AttendancePct"],
        "TotalAbsences":  summary[f"Sem{sem}_TotalAbsences"],
        "BarredCount":    summary[f"Sem{sem}_BarredSubjects"],
        "CGPA":           summary[f"Sem{sem}_CGPA"],
        "TotalCarry":     round(sum(r["carry_total"] for r in results.values()), 1),
        "TotalFinal":     round(sum(r["final_exam"] for r in results.values()), 1),
        "TotalMarks":     round(sum(r["total"] for r in results.values()), 1),
        "SubjectsFailed": summary[f"Sem{sem}_SubjectsFailed"],
    }
    for subject, r in results.items():
        stats.update({f"{subject}_Absences": r["absences"], f"{subject}_CarryTotal": r["carry_total"],
                      f"{subject}_FinalExam": r["final_exam"], f"{subject}_GradePoint": r["grade_point"]})
    points = [r["grade_point"] for r in results.values()]
    stats["MinGradePoint"] = min(points)
    stats["LowSubjectCount"] = sum(1 for p in points if p < 2.0)
    # Same rule train_model.py uses for "at risk in this semester"
    stats["AtRisk"] = int(stats["CGPA"] < 2.5 or stats["AttendancePct"] < 64.3 or stats["BarredCount"] > 0
                          or stats["SubjectsFailed"] >= 2 or stats["TotalCarry"] < 72)
    return stats


def sliding_window_features(student, derived, prev, last) -> pd.DataFrame:
    p, l = _window_semester(derived, prev), _window_semester(derived, last)
    row = {**{f"Prev_{k}": v for k, v in p.items()}, **{f"Last_{k}": v for k, v in l.items()}}
    for col in ("AttendancePct", "CGPA", "TotalCarry", "TotalFinal", "SubjectsFailed"):
        row[f"Delta_{col}"] = l[col] - p[col]
    row["Window_AvgCGPA"] = (p["CGPA"] + l["CGPA"]) / 2
    row["StudyTimeWeekly"] = float(student.study_hours or 0)
    for column, attr in PROFILE_COLUMNS.items():
        options = FEATURE_CATEGORIES[column]
        value = getattr(student, attr)
        row[f"{column}_enc"] = options.index(value) if value in options else 0
    return pd.DataFrame([row])[FEATURES]


def predict_student_risk(student, derived):
    """(probability, label) for a student from their entered marks, or None if no marks were entered.

    Two or more semesters: the sliding-window model forecasts next semester from the last two,
    as for the preloaded students. One semester: the single-semester model behind /predict."""
    sems = derived["semesters"]
    if not sems:
        return None
    if len(sems) >= 2:
        features = sliding_window_features(student, derived, sems[-2], sems[-1])
        prob = model.predict_proba(features)[0][1]
    else:
        raw = semester_raw(derived, sems[0])
        raw.update({"study_hours": float(student.study_hours or 0), "gender": student.gender,
                    "ethnicity": student.ethnicity, "education": student.parental_education,
                    "method": student.study_method, "tutoring": student.tutoring,
                    "extracurricular": student.extracurricular, "sports": student.sports,
                    "music": student.music, "volunteering": student.volunteering})
        prob = model_sem3.predict_proba(build_predict_features(raw))[0][1]
    prob = round(float(prob), 4)
    return prob, ("At-Risk" if prob >= 0.5 else "Safe")


EMAIL_RE   = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
NAME_KEYS  = ("FullName", "Name", "Full Name", "StudentName", "full_name")
EMAIL_KEYS = ("Email", "email", "EmailAddress", "Email Address")


def _contact_values(data):
    name = _row_value(data, *NAME_KEYS, default=None)
    email = _row_value(data, *EMAIL_KEYS, default=None)
    return (str(name).strip()[:100] if name is not None else None,
            str(email).strip().lower() if email is not None else None)


def contact_error(data, student_id=None):
  
    _, email = _contact_values(data)
    if not email:
        return None
    if not EMAIL_RE.match(email) or len(email) > 120:
        return f"'{email}' is not a valid email address."
    owner = Student.query.filter(Student.email == email,
                                 Student.student_id != str(student_id)).first()
    if owner:
        return f"Email {email} is already used by student {owner.student_id}."
    return None


def _apply_contacts(student, data):
 
    name, email = _contact_values(data)
    if name:
        student.full_name = name
    if email and contact_error(data, student.student_id) is None:
        student.email = email


def _sync_student_payload(student, pred, data):
    _apply_contacts(student, data)
    student.age = _clean_int(data, "Age", student.age or 20)
    student.gender = _clean_text(data, "Gender", student.gender or "Male")
    student.ethnicity = _clean_text(data, "Ethnicity", student.ethnicity or "Malay")
    student.parental_education = _clean_text(
        data, "ParentalEducation", student.parental_education or "Secondary School (SPM)")
    student.study_hours = _clean_float(data, "StudyTimeWeekly", student.study_hours or 10.0)
    student.study_method = _clean_text(data, "StudyMethod", student.study_method or "Mixed")
    student.tutoring = _clean_text(data, "Tutoring", student.tutoring or "No")
    student.extracurricular = _clean_text(data, "Extracurricular", student.extracurricular or "No")
    student.sports = _clean_text(data, "Sports", student.sports or "No")
    student.music = _clean_text(data, "Music", student.music or "No")
    student.volunteering = _clean_text(data, "Volunteering", student.volunteering or "No")


    derived = derive_academic_summary(data)
    summary = derived["summary"]

    def pick(key, current):
        return summary[key] if key in summary else _clean_float(data, key, current)

    for sem in (1, 2, 3):
        setattr(pred, f"sem{sem}_cgpa", pick(f"Sem{sem}_CGPA", getattr(pred, f"sem{sem}_cgpa") or 0))
        setattr(pred, f"sem{sem}_att", pick(f"Sem{sem}_AttendancePct", getattr(pred, f"sem{sem}_att") or 0))
        setattr(pred, f"sem{sem}_barred",
                int(pick(f"Sem{sem}_BarredSubjects", getattr(pred, f"sem{sem}_barred") or 0)))
    pred.avg_cgpa = pick("AvgCGPA", pred.avg_cgpa or 0)
    pred.overall_att = pick("OverallAttendancePct", pred.overall_att or 0)
    pred.att_trend = pick("AttendanceTrend", pred.att_trend or 0)
    pred.total_failed = int(pick("TotalFailedSubjects", pred.total_failed or 0))
    pred.total_barred = int(pick("TotalBarredSubjects", pred.total_barred or 0))

    for (sem, subject), result in derived["subjects"].items():
        assessment = Assessment.query.filter_by(
            student_id=student.student_id, semester=sem, subject=subject).first()
        if not assessment:
            assessment = Assessment(student_id=student.student_id, semester=sem, subject=subject)
            db.session.add(assessment)
        assessment.quiz = result["quiz"]
        assessment.assignment = result["assignment"]
        assessment.carry_total = result["carry_total"]
        assessment.final_exam = result["final_exam"]
        assessment.total = result["total"]
        assessment.grade = result["grade"]
        assessment.grade_point = result["grade_point"]
        assessment.pass_fail = "Pass" if result["passed"] else "Fail"

        attendance = AttendanceRecord.query.filter_by(
            student_id=student.student_id, semester=sem, subject=subject).first()
        if not attendance:
            attendance = AttendanceRecord(student_id=student.student_id, semester=sem, subject=subject)
            db.session.add(attendance)
        attendance.absences = result["absences"]
        attendance.attendance = result["attendance"]
        attendance.barred = result["barred"]

    scored = predict_student_risk(student, derived)
    if scored:
        # Marks entered: the model decides, whatever risk values were sent
        pred.risk_probability, pred.prediction_label = scored
        pred.risk_level = get_risk_level(pred.risk_probability)
    else:
        # No marks to score from: use a supplied result, else keep the current one
        supplied = supplied_prediction(data)
        if supplied:
            pred.risk_probability, pred.prediction_label, pred.risk_level = supplied


def supplied_prediction(data):
    """(probability, label, level) given in the data itself, or None if it holds no result."""
    label = parse_label(_row_value(data, *LABEL_KEYS))
    prob = float(_row_value(data, "RiskProbability", "risk_probability", default=0))
    prob = prob / 100 if prob > 1 else prob
    if not label:
        if not prob:
            return None
        label = "At-Risk" if prob >= 0.5 else "Safe"
    level = str(_row_value(data, "RiskLevel", "risk_level", default="")).strip()
    if level not in ("High Risk", "Medium Risk", "Low Risk"):
        # A label without a probability: At-Risk is at least the Medium band
        level = "Medium Risk" if label == "At-Risk" and not prob else get_risk_level(prob)
    return prob, label, level


def _risk_summary(pred) -> str:
    if is_pending(pred):
        return "Not predicted yet: enter marks to get a prediction."
    return f"Prediction: {pred.prediction_label} ({pred.risk_level}, {pred.risk_probability * 100:.1f}%)."


def _student_full_payload(student, pred):
    payload = {
        "student_id": student.student_id,
        "section_id": student.section_id,
        "FullName": student.full_name or "",
        "Email": student.email or "",
        "Age": student.age,
        "Gender": student.gender,
        "Ethnicity": student.ethnicity,
        "ParentalEducation": student.parental_education,
        "StudyTimeWeekly": student.study_hours,
        "StudyMethod": student.study_method,
        "Tutoring": student.tutoring,
        "Extracurricular": student.extracurricular,
        "Sports": student.sports,
        "Music": student.music,
        "Volunteering": student.volunteering,
        "Sem1_CGPA": pred.sem1_cgpa if pred else 0,
        "Sem2_CGPA": pred.sem2_cgpa if pred else 0,
        "Sem3_CGPA": pred.sem3_cgpa if pred else 0,
        "AvgCGPA": pred.avg_cgpa if pred else 0,
        "Sem1_AttendancePct": pred.sem1_att if pred else 0,
        "Sem2_AttendancePct": pred.sem2_att if pred else 0,
        "Sem3_AttendancePct": pred.sem3_att if pred else 0,
        "OverallAttendancePct": pred.overall_att if pred else 0,
        "AttendanceTrend": pred.att_trend if pred else 0,
        "Sem1_BarredSubjects": pred.sem1_barred if pred else 0,
        "Sem2_BarredSubjects": pred.sem2_barred if pred else 0,
        "Sem3_BarredSubjects": pred.sem3_barred if pred else 0,
        "TotalBarredSubjects": pred.total_barred if pred else 0,
        "TotalFailedSubjects": pred.total_failed if pred else 0,
        "RiskProbability": risk_pct(pred) if pred else None,
        "PredictionLabel": pred.prediction_label if pred else PENDING_LABEL,
        "RiskLevel": pred.risk_level if pred else PENDING_LEVEL,
    }
    for sem in (1, 2, 3):
        for subject in SUBJECTS:
            prefix = f"Sem{sem}_{subject}"
            assessment = Assessment.query.filter_by(
                student_id=student.student_id, semester=sem, subject=subject).first()
            attendance = AttendanceRecord.query.filter_by(
                student_id=student.student_id, semester=sem, subject=subject).first()
            payload[f"{prefix}_Quiz"] = assessment.quiz if assessment else None
            payload[f"{prefix}_Assignment"] = assessment.assignment if assessment else None
            payload[f"{prefix}_FinalExam"] = assessment.final_exam if assessment else None
            payload[f"{prefix}_Absences"] = attendance.absences if attendance else None
    return payload


def _chosen_section(data):
    """(section, error) for the section_id an admin picked in the student form."""
    try:
        section = db.session.get(ClassSection, int(data.get("section_id") or 0))
    except (TypeError, ValueError):
        section = None
    if not section:
        return None, "Choose a section for this student."
    if section.is_archived:
        return None, f"{section.section_name} is archived. Choose an active section."
    return section, None


def _admin_section_options():
    """Active sections for the admin's student form, labelled with their lecturer."""
    sections = (ClassSection.query.filter_by(is_archived=False)
                .order_by(ClassSection.section_name.asc()).all())
    return [{"id": s.id, "label": f"{s.section_name} ({s.lecturer.full_name if s.lecturer else 'no lecturer'})"}
            for s in sections]


@app.route("/api/students/add", methods=["POST"])
@login_required
def api_add_student():
    try:
        data       = request.get_json() or {}
        student_id = str(data.get("student_id", "")).strip()
        if not student_id:
            return jsonify({"success": False, "error": "Student ID is required."}), 400
        if Student.query.filter_by(student_id=student_id).first():
            return jsonify({"success": False,
                            "error": f"Student ID {student_id} already exists."}), 400
        if err := contact_error(data, student_id):
            return jsonify({"success": False, "error": err}), 400
        if session.get("admin_logged_in"):
            section, err = _chosen_section(data)
            if err:
                return jsonify({"success": False, "error": err}), 400
        else:
            section = get_active_section()
            if not section:
                return jsonify({"success": False, "error": "Create or upload a class section before adding students."}), 400
        s = Student(student_id=student_id, section_id=section.id, registration_status="preloaded")
        p = Prediction(
            student_id=student_id,
            sem1_cgpa=0, sem2_cgpa=0, sem3_cgpa=0, avg_cgpa=0,
            overall_att=0, att_trend=0, risk_probability=0.0,
            prediction_label=PENDING_LABEL, risk_level=PENDING_LEVEL,
        )
        db.session.add(s)
        db.session.add(p)
        _sync_student_payload(s, p, data)
        db.session.commit()
        return jsonify({"success": True, "message": f"Student {student_id} added. {_risk_summary(p)}"})
    except MarkError as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 500


ID_KEYS = ("StudentID", "student_id", "Student_ID", "id")


class FileError(ValueError):
    """An uploaded file that cannot be read as a student list."""


def read_student_file(upload) -> pd.DataFrame:
    """The rows of an uploaded .csv or .xlsx student list."""
    filename = upload.filename.lower()
    # IDs stay text, so 0123 keeps its zero and a blank ID does not turn 1001 into 1001.0
    as_text = {key: str for key in ID_KEYS}
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(upload, dtype=as_text)
        elif filename.endswith(".xlsx"):
            df = pd.read_excel(upload, dtype=as_text)
        else:
            raise FileError("Only .csv and .xlsx files are supported. Save older .xls files as .xlsx first.")
    except FileError:
        raise
    except Exception:
        raise FileError("This file could not be read. Save it again as .csv (UTF-8) or .xlsx and retry.") from None
    df.columns = [str(c).strip() for c in df.columns]
    if not any(key in df.columns for key in ID_KEYS):
        raise FileError("The file needs a StudentID column.")
    return df


@app.route("/api/students/import", methods=["POST"])
@login_required
def api_import_students():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify({"success": False, "error": "Please choose a CSV or Excel file."}), 400

    try:
        df = read_student_file(upload)
        imported = skipped = 0
        active_section = get_active_section()
        if session.get("lecturer_logged_in") and not active_section:
            return jsonify({"success": False, "error": "Create or upload a class section before importing students."}), 400
        for idx, row in df.iterrows():
            row_dict = {str(k).strip(): v for k, v in row.to_dict().items()}
            student_id = str(
                row_dict.get("student_id")
                or row_dict.get("StudentID")
                or row_dict.get("Student_ID")
                or row_dict.get("id")
                or ""
            ).strip()
            if not student_id or student_id.lower() == "nan":
                skipped += 1
                continue
            if Student.query.filter_by(student_id=student_id).first():
                skipped += 1
                continue

            def val(*names, default=None):
                for name in names:
                    raw = row_dict.get(name)
                    if pd.notna(raw) and str(raw).strip():
                        return raw
                return default

            s = Student(
                student_id=student_id,
                section_id=active_section.id if active_section else None,
                registration_status="preloaded",
                age=int(float(val("Age", "age", default=20))),
                gender=str(val("Gender", "gender", default="Male")),
                ethnicity=str(val("Ethnicity", "ethnicity", default="Malay")),
                parental_education=str(val("ParentalEducation", "parental_education", default="Secondary School (SPM)")),
                study_hours=float(val("StudyTimeWeekly", "study_hours", default=10.0)),
                study_method=str(val("StudyMethod", "study_method", default="Mixed")),
                tutoring=str(val("Tutoring", "tutoring", default="No")),
                extracurricular=str(val("Extracurricular", "extracurricular", default="No")),
                sports=str(val("Sports", "sports", default="No")),
                music=str(val("Music", "music", default="No")),
                volunteering=str(val("Volunteering", "volunteering", default="No")),
            )
            _apply_contacts(s, row_dict)
            risk_prob, label, level = supplied_prediction(row_dict) or (0.0, PENDING_LABEL, PENDING_LEVEL)
            p = Prediction(
                student_id=student_id,
                sem1_cgpa=float(val("Sem1_CGPA", "sem1_cgpa", default=0)),
                sem2_cgpa=float(val("Sem2_CGPA", "sem2_cgpa", default=0)),
                sem3_cgpa=float(val("Sem3_CGPA", "sem3_cgpa", default=0)),
                avg_cgpa=float(val("AvgCGPA", "avg_cgpa", default=0)),
                sem1_att=float(val("Sem1_AttendancePct", "sem1_att", default=0)),
                sem2_att=float(val("Sem2_AttendancePct", "sem2_att", default=0)),
                sem3_att=float(val("Sem3_AttendancePct", "sem3_att", default=0)),
                overall_att=float(val("OverallAttendancePct", "overall_att", default=0)),
                att_trend=float(val("AttendanceTrend", "att_trend", default=0)),
                risk_probability=risk_prob, prediction_label=label, risk_level=level,
            )
            db.session.add(s)
            db.session.add(p)
            if semesters_with_marks(row_dict):
                try:
                    _sync_student_payload(s, p, row_dict)
                except MarkError as e:
                    raise MarkError(f"{_row_label(row_dict, idx)}: {e}") from None
            imported += 1

        db.session.commit()
        return jsonify({
            "success": True,
            "message": f"Imported {imported} student(s). Skipped {skipped}.",
            "imported": imported,
            "skipped": skipped,
        })
    except (MarkError, FileError) as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 500


def _row_value(row_dict, *names, default=None):
    for name in names:
        raw = row_dict.get(name)
        if pd.notna(raw) and str(raw).strip():
            return raw
    return default


def _row_label(row_dict, idx):
    """'Row 5 (S1001)' for error messages; row numbers match the spreadsheet, header = row 1."""
    sid = _row_value(row_dict, "StudentID", "student_id", "Student_ID", "id", default="")
    return f"Row {idx + 2}" + (f" ({str(sid).strip()})" if str(sid).strip() else "")


@app.route("/lecturer/switch-section/<int:section_id>")
@lecturer_required
def switch_section(section_id):
    section = ClassSection.query.get_or_404(section_id)
    if section.lecturer_id != current_lecturer_id():
        abort(403)
    session["active_section_id"] = section.id
   
    tab = request.args.get("tab", "")
    return redirect(url_for("lecturer_dashboard") + (f"#{tab}" if re.fullmatch(r"[a-z]+", tab) else ""))


@app.route("/api/students/id-range")
@login_required
def api_student_id_range():
    return jsonify({"success": True, **student_id_range()})


@app.route("/api/sections")
@lecturer_required
def api_sections():
    rows = []
    for section in lecturer_sections(include_archived=True):
        q = (db.session.query(Student, Prediction)
             .join(Prediction, Student.student_id == Prediction.student_id)
             .filter(Student.section_id == section.id))
        total = Student.query.filter_by(section_id=section.id).count()
        at_risk = q.filter(Prediction.prediction_label == "At-Risk").count()
        avg_cgpa = q.with_entities(avg_recorded(Prediction.avg_cgpa)).scalar() or 0
        student_rows = q.order_by(Prediction.risk_probability.desc()).all()
        rows.append({
            "id": section.id,
            "name": section.section_name,
            "semester": section.current_semester,
            "sem_depth": section.sem_depth,
            "students": total,
            "at_risk": at_risk,
            "avg_cgpa": round(float(avg_cgpa), 2),
            "archived": section.is_archived,
            "active": section.id == session.get("active_section_id"),
            "model": "XGBoost" if XGBOOST_AVAILABLE else "GradientBoosting fallback",
            "student_rows": [{
                "id": s.student_id,
                "name": s.full_name or "",
                "gender": s.gender or "-",
                "avg_cgpa": round(float(p.avg_cgpa or 0), 2),
                "risk_level": p.risk_level,
                "prediction": p.prediction_label,
                "risk_prob": risk_pct(p),
            } for s, p in student_rows],
        })
    return jsonify({"sections": rows})


@app.route("/api/sections/template")
@lecturer_required
def section_template():
    sem_depth = int(request.args.get("semester", 3))
    cols = expected_template_columns(max(1, min(3, sem_depth)))
    sample = {c: "" for c in cols}
    sample.update({
        "StudentID": "S1001", "FullName": "Nur Aisyah binti Rahman",
        "Email": "aisyah.rahman@student.example.edu.my", "Age": 20, "Gender": "Female",
        "Ethnicity": "Malay", "ParentalEducation": "Secondary School (SPM)",
        "StudyTimeWeekly": 10, "StudyMethod": "Mixed",
        "Tutoring": "No", "Extracurricular": "Yes",
        "Sports": "No", "Music": "No", "Volunteering": "Yes",
    })
   
    csv_text = pd.DataFrame([sample], columns=cols).to_csv(index=False)
    return Response(csv_text, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=section_sem{sem_depth}_template.csv"})


def students_of_other_lecturers(df, lecturer_id) -> list[str]:
    """IDs in the file that already belong to a class section of a different lecturer."""
    ids = list(dict.fromkeys(
        str(_row_value(row, *ID_KEYS, default="")).strip() for row in df.to_dict("records")))
    taken = set()
    for start in range(0, len(ids), 500):
        taken.update(sid for (sid,) in db.session.query(Student.student_id)
                     .join(ClassSection, Student.section_id == ClassSection.id)
                     .filter(Student.student_id.in_(ids[start:start + 500]),
                             ClassSection.lecturer_id != lecturer_id))
    return [sid for sid in ids if sid in taken]


@app.route("/api/sections/upload", methods=["POST"])
@lecturer_required
def upload_section():
    upload = request.files.get("csv_file")
    section_name = request.form.get("section_name", "").strip()
    current_semester = int(request.form.get("current_semester", 3))
    if not upload or not upload.filename or not section_name:
        return jsonify({"success": False, "error": "Section name and a CSV or Excel file are required."}), 400
    try:
        df = fill_derived_columns(read_student_file(upload))
        lecturer_id = current_lecturer_id()
        # Checked before anything is saved or trained, so a blocked file changes nothing
        if blocked := students_of_other_lecturers(df, lecturer_id):
            shown = ", ".join(blocked[:20]) + (f" and {len(blocked) - 20} more" if len(blocked) > 20 else "")
            count = "1 student is" if len(blocked) == 1 else f"{len(blocked)} students are"
            return jsonify({
                "success": False,
                "error": f"Nothing was uploaded: {count} already in another lecturer's class: {shown}. "
                         "Remove them from the file, or ask the admin to move them to your section.",
                "blocked_ids": blocked,
            }), 409
        section = ClassSection.query.filter_by(
            lecturer_id=lecturer_id, section_name=section_name).first()
        if not section:
            section = ClassSection(
                lecturer_id=lecturer_id,
                section_name=section_name,
                current_semester=current_semester,
            )
            db.session.add(section)
            db.session.flush()
        else:
            section.current_semester = current_semester

        safe_name = secure_filename(f"{section_name}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.csv")
        csv_path = os.path.join(UPLOAD_FOLDER, safe_name)
        df.to_csv(csv_path, index=False)
        try:
            model_name = train_model_for_section(csv_path, section)
            section.dataset_path = csv_path
            model_note = f"Trained {model_name} sem-depth {section.sem_depth} model."
        except TrainingSkipped as e:
            # A plain student list still imports; any model the section already has is kept
            os.remove(csv_path)
            model_note = f"No section model was trained from this file: {e}."

        imported = updated = skipped = pending = 0
        for _, row in df.iterrows():
            row_dict = {str(k).strip(): v for k, v in row.to_dict().items()}
            student_id = str(_row_value(row_dict, "StudentID", "student_id", "Student_ID", "id", default="")).strip()
            if not student_id or student_id.lower() == "nan":
                skipped += 1
                continue
            student = Student.query.filter_by(student_id=student_id).first()
            is_new = student is None
            if is_new:
                student = Student(student_id=student_id, registration_status="preloaded")
                db.session.add(student)
            student.section_id = section.id
            pred = Prediction.query.filter_by(student_id=student_id).first()
            if not pred:
                pred = Prediction(student_id=student_id, risk_probability=0,
                                  prediction_label=PENDING_LABEL, risk_level=PENDING_LEVEL)
                db.session.add(pred)
            _sync_student_payload(student, pred, row_dict)
            pending += 1 if is_pending(pred) else 0
            imported += 1 if is_new else 0
            updated += 0 if is_new else 1

        if not imported + updated:
            raise FileError("No students found: every row has a blank StudentID.")
        if session.get("active_section_id") is None:
            session["active_section_id"] = section.id
        db.session.commit()
        message = f"{section.section_name}: {imported} added, {updated} updated, {skipped} skipped."
        if pending:
            message += f" {pending} not predicted yet: enter their marks to get a prediction."
        return jsonify({
            "success": True,
            "message": f"{message} {model_note}",
            "students_loaded": imported + updated,
            "pending": pending,
        })
    except (MarkError, FileError) as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/students/<student_id>/full")
@login_required
def api_student_full(student_id):
    student = Student.query.filter_by(student_id=str(student_id)).first()
    if not student:
        return jsonify({"success": False, "error": "Student not found."}), 404
    if not staff_can_access_student(student):
        return jsonify({"success": False, "error": "Not allowed for this student."}), 403
    pred = Prediction.query.filter_by(student_id=student.student_id).first()
    return jsonify({"success": True, "student": _student_full_payload(student, pred)})


@app.route("/api/students/update/<student_id>", methods=["POST"])
@login_required
def api_update_student(student_id):
    try:
        student = Student.query.filter_by(student_id=str(student_id)).first()
        if not student:
            return jsonify({"success": False, "error": "Student not found."}), 404
        if not staff_can_access_student(student):
            return jsonify({"success": False, "error": "Not allowed for this student."}), 403
        data = request.get_json() or {}
        original_id = student.student_id
        if err := contact_error(data, original_id):
            return jsonify({"success": False, "error": err}), 400
        if session.get("admin_logged_in") and "section_id" in data:
            section, err = _chosen_section(data)
            if err:
                return jsonify({"success": False, "error": err}), 400
            student.section_id = section.id
        new_id = str(data.get("student_id", student.student_id)).strip()
        if new_id and new_id != student.student_id:
            if Student.query.filter_by(student_id=new_id).first():
                return jsonify({"success": False,
                                "error": f"Student ID {new_id} already exists."}), 400
            old_id = student.student_id
            for assessment in Assessment.query.filter_by(student_id=old_id).all():
                assessment.student_id = new_id
            for attendance in AttendanceRecord.query.filter_by(student_id=old_id).all():
                attendance.student_id = new_id
            for intervention in Intervention.query.filter_by(student_id=old_id).all():
                intervention.student_id = new_id
            for notice in RiskNotification.query.filter_by(student_id=old_id).all():
                notice.student_id = new_id
            student.student_id = new_id
        pred = (Prediction.query.filter_by(student_id=student.student_id).first()
                or Prediction.query.filter_by(student_id=original_id).first())
        if not pred:
            pred = Prediction(
                student_id=student.student_id,
                sem1_cgpa=0, sem2_cgpa=0, sem3_cgpa=0, avg_cgpa=0,
                overall_att=0, att_trend=0, risk_probability=0.0,
                prediction_label=PENDING_LABEL, risk_level=PENDING_LEVEL,
            )
            db.session.add(pred)
        else:
            pred.student_id = student.student_id
        _sync_student_payload(student, pred, data)
        db.session.commit()
        return jsonify({"success": True, "message": f"Student {student.student_id} updated. {_risk_summary(pred)}"})
    except MarkError as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/students/delete/<student_id>", methods=["DELETE"])
@login_required
def api_delete_student(student_id):
    try:
        s = Student.query.filter_by(student_id=str(student_id)).first()
        if not s:
            return jsonify({"success": False,
                            "error": f"Student ID {student_id} not found."}), 404
        if not staff_can_access_student(s):
            return jsonify({"success": False, "error": "Not allowed for this student."}), 403
        db.session.delete(s)
        db.session.commit()
        return jsonify({"success": True, "message": f"Student {student_id} deleted."})
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "error": str(e)}), 500




INTERVENTION_TYPES    = ["Meeting", "Email / Message", "Counselling Referral",
                         "Academic Advising", "Tutoring Referral"]
INTERVENTION_STATUSES = ["Open", "In Progress", "Resolved"]


def current_staff_identity():
    if session.get("lecturer_logged_in"):
        return session.get("lecturer_user"), "lecturer"
    return session.get("admin_user"), "admin"


def _parse_date(value):
    value = (value or "").strip()
    return date.fromisoformat(value) if value else None


@app.route("/api/students/<student_id>/interventions", methods=["GET", "POST"])
@login_required
def api_student_interventions(student_id):
    student = Student.query.filter_by(student_id=str(student_id)).first()
    if not student:
        return jsonify({"success": False, "error": "Student not found."}), 404
    if not staff_can_access_student(student):
        return jsonify({"success": False, "error": "Not allowed for this student."}), 403

    if request.method == "POST":
        data = request.get_json() or {}
        action_type = str(data.get("action_type", "")).strip()
        status = str(data.get("status", "Open")).strip()
        notes = str(data.get("notes", "")).strip()
        if action_type not in INTERVENTION_TYPES:
            return jsonify({"success": False, "error": "Choose a valid action type."}), 400
        if status not in INTERVENTION_STATUSES:
            return jsonify({"success": False, "error": "Choose a valid status."}), 400
        if not notes:
            return jsonify({"success": False, "error": "Notes are required."}), 400
        try:
            follow_up = _parse_date(data.get("follow_up_date"))
        except ValueError:
            return jsonify({"success": False, "error": "Follow-up date must be YYYY-MM-DD."}), 400
        author, role = current_staff_identity()
        db.session.add(Intervention(
            student_id=student.student_id, action_type=action_type, notes=notes[:4000],
            status=status, follow_up_date=follow_up,
            created_by=author, created_by_role=role,
        ))
        db.session.commit()

    rows = (Intervention.query.filter_by(student_id=student.student_id)
            .order_by(Intervention.created_at.desc()).all())
    pred = Prediction.query.filter_by(student_id=student.student_id).first()
    return jsonify({
        "success": True,
        "student_id": student.student_id,
        "student_name": student.full_name or "",
        "student_email": student.email or "",
        "risk_level": pred.risk_level if pred else None,
        "risk_prob": risk_pct(pred) if pred else None,
        "types": INTERVENTION_TYPES,
        "statuses": INTERVENTION_STATUSES,
        "interventions": [r.to_dict() for r in rows],
    })


@app.route("/api/interventions/<int:intervention_id>", methods=["POST"])
@login_required
def api_update_intervention(intervention_id):
    row = db.session.get(Intervention, intervention_id)
    if not row:
        return jsonify({"success": False, "error": "Intervention not found."}), 404
    if not staff_can_access_student(row.student):
        return jsonify({"success": False, "error": "Not allowed for this student."}), 403
    data = request.get_json() or {}
    if "status" in data:
        if data["status"] not in INTERVENTION_STATUSES:
            return jsonify({"success": False, "error": "Choose a valid status."}), 400
        row.status = data["status"]
    if "follow_up_date" in data:
        try:
            row.follow_up_date = _parse_date(data.get("follow_up_date"))
        except ValueError:
            return jsonify({"success": False, "error": "Follow-up date must be YYYY-MM-DD."}), 400
    db.session.commit()
    return jsonify({"success": True, "intervention": row.to_dict()})


@app.route("/api/interventions")
@login_required
def api_interventions():
    """Case list across every student the current staff member can see."""
    show = request.args.get("show", "open")
    q = (db.session.query(Intervention, Prediction, Student.full_name)
         .join(Student, Student.student_id == Intervention.student_id)
         .outerjoin(Prediction, Prediction.student_id == Intervention.student_id)
         .filter(lecturer_section_filter()))
    if show == "open":
        q = q.filter(Intervention.status != "Resolved")
    rows = (q.order_by(Intervention.follow_up_date.is_(None),
                       Intervention.follow_up_date.asc(),
                       Intervention.created_at.desc())
            .limit(200).all())
    open_count = (db.session.query(db.func.count(Intervention.id))
                  .join(Student, Student.student_id == Intervention.student_id)
                  .filter(lecturer_section_filter(), Intervention.status != "Resolved")
                  .scalar())
    today = date.today()
    return jsonify({
        "open_count": open_count,
        "statuses": INTERVENTION_STATUSES,
        "interventions": [{
            **i.to_dict(),
            "student_name": name or "",
            "risk_level": p.risk_level if p else None,
            "overdue": bool(i.follow_up_date and i.follow_up_date < today and i.status != "Resolved"),
        } for i, p, name in rows],
    })



#  ADMIN: lecturer accounts and section assignment
def _lecturer_summary(lecturer: Lecturer) -> dict:
    section_ids = [s.id for s in lecturer.sections]
    students = at_risk = 0
    if section_ids:
        students = Student.query.filter(Student.section_id.in_(section_ids)).count()
        at_risk = (db.session.query(Prediction)
                   .join(Student, Student.student_id == Prediction.student_id)
                   .filter(Student.section_id.in_(section_ids),
                           Prediction.prediction_label == "At-Risk").count())
    return {
        "id": lecturer.id,
        "username": lecturer.username,
        "full_name": lecturer.full_name,
        "email": lecturer.email or "",
        "is_active": lecturer.is_active,
        "sections": len(section_ids),
        "students": students,
        "at_risk": at_risk,
        "created_at": lecturer.created_at.strftime("%Y-%m-%d") if lecturer.created_at else "",
    }


@app.route("/api/admin/lecturers", methods=["GET", "POST"])
@admin_required
def api_admin_lecturers():
    if request.method == "POST":
        data = request.get_json() or {}
        username = str(data.get("username", "")).strip()
        full_name = str(data.get("full_name", "")).strip()
        email = str(data.get("email", "")).strip() or None
        password = str(data.get("password", ""))
        if not username or not full_name:
            return jsonify({"success": False, "error": "Username and full name are required."}), 400
        if len(password) < 8:
            return jsonify({"success": False, "error": "Password must be at least 8 characters."}), 400
        if Lecturer.query.filter_by(username=username).first():
            return jsonify({"success": False, "error": f"Username '{username}' is already taken."}), 400
        lecturer = Lecturer(username=username, full_name=full_name, email=email, is_active=True)
        lecturer.set_password(password)
        db.session.add(lecturer)
        db.session.commit()
        return jsonify({"success": True, "message": f"Lecturer '{username}' created."})

    lecturers = Lecturer.query.order_by(Lecturer.full_name.asc()).all()
    return jsonify({"lecturers": [_lecturer_summary(l) for l in lecturers]})


@app.route("/api/admin/lecturers/<int:lecturer_id>/status", methods=["POST"])
@admin_required
def api_admin_lecturer_status(lecturer_id):
    lecturer = db.session.get(Lecturer, lecturer_id)
    if not lecturer:
        return jsonify({"success": False, "error": "Lecturer not found."}), 404
    lecturer.is_active = bool((request.get_json() or {}).get("is_active"))
    db.session.commit()
    state = "activated" if lecturer.is_active else "deactivated"
    return jsonify({"success": True, "message": f"{lecturer.full_name} {state}."})


@app.route("/api/admin/lecturers/<int:lecturer_id>/password", methods=["POST"])
@admin_required
def api_admin_lecturer_password(lecturer_id):
    lecturer = db.session.get(Lecturer, lecturer_id)
    if not lecturer:
        return jsonify({"success": False, "error": "Lecturer not found."}), 404
    password = str((request.get_json() or {}).get("password", ""))
    if len(password) < 8:
        return jsonify({"success": False, "error": "Password must be at least 8 characters."}), 400
    lecturer.set_password(password)
    db.session.commit()
    return jsonify({"success": True, "message": f"Password reset for {lecturer.full_name}."})


@app.route("/api/admin/sections")
@admin_required
def api_admin_sections():
    sections = ClassSection.query.order_by(ClassSection.section_name.asc()).all()
    return jsonify({"sections": [{
        "id": s.id,
        "name": s.section_name,
        "semester": s.current_semester,
        "lecturer_id": s.lecturer_id,
        "lecturer_name": s.lecturer.full_name if s.lecturer else "-",
        "students": Student.query.filter_by(section_id=s.id).count(),
        "archived": s.is_archived,
    } for s in sections]})


@app.route("/api/admin/sections/<int:section_id>/assign", methods=["POST"])
@admin_required
def api_admin_assign_section(section_id):
    section = db.session.get(ClassSection, section_id)
    if not section:
        return jsonify({"success": False, "error": "Section not found."}), 404
    lecturer = db.session.get(Lecturer, int((request.get_json() or {}).get("lecturer_id") or 0))
    if not lecturer:
        return jsonify({"success": False, "error": "Lecturer not found."}), 404
    clash = ClassSection.query.filter_by(lecturer_id=lecturer.id,
                                         section_name=section.section_name).first()
    if clash and clash.id != section.id:
        return jsonify({"success": False,
                        "error": f"{lecturer.full_name} already has a section named {section.section_name}."}), 400
    section.lecturer_id = lecturer.id
    db.session.commit()
    return jsonify({"success": True,
                    "message": f"{section.section_name} assigned to {lecturer.full_name}."})




@app.route("/api/risk-split")
@login_required
def api_risk_split():
    q = scoped_prediction_query()
    return jsonify({
        "Safe":    q.filter(Prediction.prediction_label == "Safe").count(),
        "At-Risk": q.filter(Prediction.prediction_label == "At-Risk").count(),
        "Pending": q.filter(Prediction.prediction_label == PENDING_LABEL).count(),
    })


@app.route("/api/risk-levels")
@login_required
def api_risk_levels():
    q = scoped_prediction_query()
    return jsonify({
        "High Risk":   q.filter(Prediction.risk_level == "High Risk").count(),
        "Medium Risk": q.filter(Prediction.risk_level == "Medium Risk").count(),
        "Low Risk":    q.filter(Prediction.risk_level == "Low Risk").count(),
    })


@app.route("/api/ethnicity-risk")
@login_required
def api_ethnicity_risk():
    rows = (db.session.query(
                Student.ethnicity,
                db.func.count(Prediction.student_id).label("total"),
                db.func.sum(db.case(
                    (Prediction.prediction_label != PENDING_LABEL, 1), else_=0
                )).label("predicted"),
                db.func.sum(db.case(
                    (Prediction.prediction_label == "At-Risk", 1), else_=0
                )).label("at_risk"))
            .join(Prediction, Student.student_id == Prediction.student_id)
            .filter(lecturer_section_filter())
            .group_by(Student.ethnicity).all())
    result = [{"ethnicity": r.ethnicity,
               "total": r.total,
               "at_risk_pct": round(r.at_risk / r.predicted * 100, 1) if r.predicted else 0}
              for r in rows]
    return jsonify(sorted(result, key=lambda x: x["at_risk_pct"], reverse=True))


@app.route("/api/gender-risk")
@login_required
def api_gender_risk():
    rows = (db.session.query(
                Student.gender,
                db.func.count(Prediction.student_id).label("total"),
                db.func.sum(db.case(
                    (Prediction.prediction_label != PENDING_LABEL, 1), else_=0
                )).label("predicted"),
                db.func.sum(db.case(
                    (Prediction.prediction_label == "At-Risk", 1), else_=0
                )).label("at_risk"))
            .join(Prediction, Student.student_id == Prediction.student_id)
            .filter(lecturer_section_filter())
            .group_by(Student.gender).all())
    return jsonify([{"gender": r.gender,
                     "total": r.total,
                     "at_risk_pct": round(r.at_risk / r.predicted * 100, 1) if r.predicted else 0}
                    for r in rows])


@app.route("/api/cgpa-trend")
@login_required
def api_cgpa_trend():
    avg = scoped_prediction_query().with_entities(
        avg_recorded(Prediction.sem1_cgpa),
        avg_recorded(Prediction.sem2_cgpa),
        avg_recorded(Prediction.sem3_cgpa),
    ).first()
    return jsonify({
        "Sem 1": round(float(avg[0] or 0), 3),
        "Sem 2": round(float(avg[1] or 0), 3),
        "Sem 3": round(float(avg[2] or 0), 3),
    })


@app.route("/api/study-method")
@login_required
def api_study_method():
    rows = (db.session.query(
                Student.study_method,
                avg_recorded(Prediction.avg_cgpa).label("avg_cgpa"))
            .join(Prediction, Student.student_id == Prediction.student_id)
            .filter(lecturer_section_filter())
            .group_by(Student.study_method).all())
    return jsonify(sorted(
        [{"method": r.study_method, "avg_cgpa": round(float(r.avg_cgpa or 0), 3)}
         for r in rows],
        key=lambda x: x["avg_cgpa"], reverse=True))


@app.route("/api/subject-pass-rate")
@login_required
def api_subject_pass_rate():
    rows = (db.session.query(
                Assessment.semester,
                Assessment.subject,
                db.func.count(Assessment.id).label("total"),
                db.func.sum(db.case((Assessment.pass_fail == "Pass", 1), else_=0)).label("passed"))
            .join(Student, Student.student_id == Assessment.student_id)
            .filter(lecturer_section_filter())
            .filter(Assessment.pass_fail.in_(["Pass", "Fail"]))
            .group_by(Assessment.semester, Assessment.subject).all())
    out = {f"Sem {n}": {subj: 0 for subj in SUBJECTS} for n in (1, 2, 3)}
    for r in rows:
        key = f"Sem {r.semester}"
        if key in out:
            out[key][r.subject] = round((r.passed or 0) / r.total * 100, 1) if r.total else 0
    return jsonify({"subjects": SUBJECTS, "semesters": out})


@app.route("/api/attendance-risk")
@login_required
def api_attendance_risk():
    bins = [(0,50,"0-50"),(51,60,"51-60"),(61,70,"61-70"),
            (71,80,"71-80"),(81,90,"81-90"),(91,100,"91-100")]
    result = []
    for lo, hi, label in bins:
        q = scoped_prediction_query()
        total   = q.filter(
            Prediction.overall_att.between(lo, hi),
            Prediction.prediction_label != PENDING_LABEL).count()
        at_risk = q.filter(
            Prediction.overall_att.between(lo, hi),
            Prediction.prediction_label == "At-Risk").count()
        result.append({"range": label,
                       "at_risk_pct": round(at_risk / total * 100, 1) if total else 0})
    return jsonify(result)


@app.route("/api/parental-education")
@login_required
def api_parental_education():
    rows = (db.session.query(
                Student.parental_education,
                avg_recorded(Prediction.avg_cgpa).label("avg_cgpa"))
            .join(Prediction, Student.student_id == Prediction.student_id)
            .filter(lecturer_section_filter())
            .group_by(Student.parental_education).all())
    return jsonify(sorted(
        [{"education": r.parental_education,
          "avg_cgpa": round(float(r.avg_cgpa or 0), 3)} for r in rows],
        key=lambda x: x["avg_cgpa"], reverse=True))


@app.route("/api/students")
@login_required
def api_students():
    search      = request.args.get("search", "").strip().lower()
    risk_filter = request.args.get("risk", "all")
    page        = int(request.args.get("page", 1))
    per_page    = 15

    q = (db.session.query(Student, Prediction)
         .join(Prediction, Student.student_id == Prediction.student_id))
    if current_lecturer_id():
        active_section = get_active_section()
        if active_section:
            q = q.filter(Student.section_id == active_section.id)
        else:
            q = q.filter(false())
    if risk_filter != "all":
        q = q.filter(Prediction.risk_level == risk_filter)
    if search:
        q = q.filter(db.or_(
            Student.student_id.ilike(f"%{search}%"),
            Student.full_name.ilike(f"%{search}%"),
            Student.email.ilike(f"%{search}%"),
            Student.gender.ilike(f"%{search}%"),
            Student.ethnicity.ilike(f"%{search}%"),
        ))
    total_rows = q.count()
    rows = (q.order_by(Prediction.risk_probability.desc())
            .offset((page - 1) * per_page).limit(per_page).all())
    records = [
        {"id": s.student_id, "name": s.full_name or "", "email": s.email or "",
         "gender": s.gender, "ethnicity": s.ethnicity,
         "attendance": round(float(p.overall_att or 0), 1),
         "avg_cgpa":   round(float(p.avg_cgpa    or 0), 2),
         "prediction": p.prediction_label,
         "risk_level": p.risk_level,
         "risk_prob":  risk_pct(p)}
        for s, p in rows
    ]
    return jsonify({"total": total_rows, "page": page,
                    "per_page": per_page, "students": records})


@app.route("/api/live-stats")
@login_required
def api_live_stats():
    # Lecturers see only the predictions they ran; the admin sees everything
    q = LivePrediction.query
    if current_lecturer_id():
        q = q.filter(LivePrediction.lecturer_id == current_lecturer_id())
    total   = q.count()
    at_risk = q.filter(LivePrediction.prediction == "At-Risk").count()
    safe    = q.filter(LivePrediction.prediction == "Safe").count()
    avg_q   = q.with_entities(db.func.avg(LivePrediction.risk_probability)).scalar()
    recent  = q.order_by(LivePrediction.timestamp.desc()).limit(10).all()
    return jsonify({
        "total":         total,
        "at_risk":       at_risk,
        "safe":          safe,
        "avg_risk_prob": round(float(avg_q or 0) * 100, 1),
        "recent": [
            {"timestamp":        r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
             "prediction":       r.prediction,
             "risk_level":       r.risk_level,
             "risk_probability": round(float(r.risk_probability) * 100, 1),
             "avg_cgpa":         round(float(r.avg_cgpa or 0), 2)}
            for r in recent
        ],
    })




@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    active_section = get_active_section() if session.get("lecturer_logged_in") else None
    confidence = model_confidence(active_section.sem_depth if active_section else 3)
    if request.method == "GET":
        return render_template("predict.html", confidence=confidence,
                               active_section=active_section,
                               xgboost_available=XGBOOST_AVAILABLE)
    try:
        f = request.form
        def flt(key, default=0.0): return float(f.get(key, default) or default)

        
        form_keys = {"Math": "math", "Science": "sci", "English": "eng"}
        sem3 = derive_academic_summary({
            f"Sem3_{subject}_{field}": f.get(f"{key}_{suffix}", "")
            for subject, key in form_keys.items()
            for field, suffix in (("Quiz", "quiz"), ("Assignment", "assn"),
                                  ("FinalExam", "final"), ("Absences", "abs3"))
        })
        if 3 not in sem3["semesters"]:
            raise ValueError("Enter the Semester 3 marks and absences for each subject.")
        subj = {key: sem3["subjects"][(3, subject)] for subject, key in form_keys.items()}

        raw = {
            
            "att3":  sem3["summary"]["Sem3_AttendancePct"],
            "abs3":  sem3["summary"]["Sem3_TotalAbsences"],
            "sem3":  sem3["summary"]["Sem3_CGPA"],
            # Per-subject carry marks
            **{f"{key}_{name}": subj[key][field]
               for key in form_keys.values()
               for name, field in (("quiz", "quiz"), ("assn", "assignment"), ("final", "final_exam"))},
            # Per-subject absences
            **{f"{key}_abs3": subj[key]["absences"] for key in form_keys.values()},
            # Student profile
            "study_hours":     flt("study_hours"),
            "gender":          f.get("gender",         "Male"),
            "ethnicity":       f.get("ethnicity",      "Malay"),
            "education":       f.get("education",      "Secondary School (SPM)"),
            "method":          f.get("method",         "Mixed"),
            "tutoring":        f.get("tutoring",       "No"),
            "extracurricular": f.get("extracurricular","No"),
            "sports":          f.get("sports",         "No"),
            "music":           f.get("music",          "No"),
            "volunteering":    f.get("volunteering",   "No"),
        }

        avg_cgpa = round(raw["sem3"], 4)   

       
        input_df     = build_predict_features(raw)
        selected_model = model_sem3
        selected_features = FEATURES_SEM3
        model_note = "Global Sem 3 model"
        if active_section and active_section.model_path and active_section.features_path:
            try:
                section_features = joblib.load(active_section.features_path)
                if set(section_features).issubset(set(input_df.columns)):
                    selected_model = joblib.load(active_section.model_path)
                    selected_features = section_features
                    model_note = f"{active_section.section_name} section model"
            except Exception:
                model_note = "Global Sem 3 model"
        scored_df = input_df.reindex(columns=selected_features, fill_value=0)
        prediction   = selected_model.predict(scored_df)[0]
        risk_prob    = round(float(selected_model.predict_proba(scored_df)[0][1]), 4)
        risk_lbl     = get_risk_level(risk_prob)
        result_label = "At-Risk" if prediction == 1 else "Safe"
        risk_factors = manual_prediction_factors(raw, risk_prob)

        
        db.session.add(LivePrediction(
            attendance=raw["att3"],
            quiz=round((raw["math_quiz"]+raw["sci_quiz"]+raw["eng_quiz"])/3, 1),
            assignment=round((raw["math_assn"]+raw["sci_assn"]+raw["eng_assn"])/3, 1),
            math=round(raw["math_quiz"]+raw["math_assn"]+raw["math_final"], 1),
            science=round(raw["sci_quiz"]+raw["sci_assn"]+raw["sci_final"], 1),
            english=round(raw["eng_quiz"]+raw["eng_assn"]+raw["eng_final"], 1),
            sem1_cgpa=raw["sem3"], sem2_cgpa=raw["sem3"], sem3_cgpa=raw["sem3"],
            avg_cgpa=avg_cgpa, study_hours=raw["study_hours"],
            absences=raw["abs3"], gender=raw["gender"],
            ethnicity=raw["ethnicity"], education=raw["education"],
            study_method=raw["method"], tutoring=raw["tutoring"],
            extracurricular=raw["extracurricular"], sports=raw["sports"],
            music=raw["music"], volunteering=raw["volunteering"],
            prediction=result_label, risk_probability=risk_prob, risk_level=risk_lbl,
            lecturer_id=current_lecturer_id(),
            section_id=active_section.id if active_section else None,
        ))
        db.session.commit()

        return render_template("predict.html",
                               prediction_text=result_label,
                               risk_prob=f"{risk_prob*100:.1f}%",
                               risk_level=risk_lbl,
                               avg_cgpa=round(avg_cgpa, 2),
                               confidence=confidence,
                               active_section=active_section,
                               model_note=model_note,
                               risk_factors=risk_factors,
                               xgboost_available=XGBOOST_AVAILABLE)
    except MarkError as e:
        db.session.rollback()
        return render_template("predict.html", errors=[str(e)],
                               confidence=confidence,
                               active_section=active_section,
                               xgboost_available=XGBOOST_AVAILABLE)
    except Exception:
        db.session.rollback()
        # Keep the technical detail in the server log; staff get a message they can act on
        app.logger.exception("Prediction failed")
        message = ("The prediction couldn't be run. Check that every mark, absence and study-hours "
                   "value is a number within its range, then try again.")
        return render_template("predict.html", errors=[message],
                               confidence=confidence,
                               active_section=active_section,
                               xgboost_available=XGBOOST_AVAILABLE)




if os.environ.get("AUTO_INIT_DB", "true").lower() == "true":
    try:
        init_db()
    except Exception as e:
        print(f"  Database initialization skipped: {e}")

if __name__ == "__main__":
    init_db()
    app.run(debug=os.environ.get("FLASK_DEBUG", "true").lower() == "true")
