"""Automated functional test for EduPredict: test cases T01 to T24.

    python tests/functional_test.py

Copies the app to a temporary folder (without .env), starts it there on a new SQLite
database, and sends requests to each main function through Flask's test client. The real
database, uploads and models are never opened. Results go to tests/functional_test_results.csv.

Not covered: browser JavaScript and layout, the deployed site, and live Gemini replies.
"""
import csv
import io
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "functional_test_results.csv"
SAMPLE = ROOT / "uat" / "sample_student_list.csv"
ADMIN, ADMIN_PW, STUDENT_PW = "testadmin", "Admin-Test-123", "Student-Test-123"
LECT_PW = "Lecturer-Test-123"


def make_local_copy(folder: Path):
    for name in ("app.py", "database.py"):
        shutil.copy2(ROOT / name, folder / name)
    for name in ("templates", "static"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, folder / name)
    (folder / "model").mkdir()
    for f in (ROOT / "model").glob("*.pkl"):
        shutil.copy2(f, folder / "model" / f.name)
    (folder / "outputs").mkdir()
    for f in (ROOT / "outputs").glob("predictions*.csv"):
        shutil.copy2(f, folder / "outputs" / f.name)


work = Path(tempfile.mkdtemp(prefix="edupredict_test_"))
make_local_copy(work)
os.environ.update(
    SECRET_KEY="functional-test-only", ADMIN_USERNAME=ADMIN, ADMIN_PASSWORD=ADMIN_PW,
    DEMO_STUDENT_PASSWORD=STUDENT_PW, GEMINI_API_KEY="", SESSION_COOKIE_SECURE="false",
    AUTO_INIT_DB="false", DATABASE_URL="sqlite:///" + (work / "test.db").as_posix())
sys.dont_write_bytecode = True
sys.path.insert(0, str(work))
import app as edu  # noqa: E402  (the copy, not the project's app.py)

db = edu.db
if (Path(edu.__file__).resolve().parent != work.resolve()
        or edu.app.config["SQLALCHEMY_DATABASE_URI"] != os.environ["DATABASE_URL"]):
    sys.exit("Safety stop: the test is not running on the temporary copy.")


# ---------------------------------------------------------------- helpers
class Browser:
    """A test client that keeps its session and sends the CSRF token, like a real page."""

    def __init__(self):
        self.c = edu.app.test_client()

    def get(self, url, **kw):
        return self.c.get(url, **kw)

    def token(self, page):
        self.c.get(page)
        with self.c.session_transaction() as s:
            return s.get("_csrf_token", "")

    def login(self, page, **fields):
        return self.c.post(page, data={**fields, "csrf_token": self.token(page)})

    def send(self, url, body=None, method="POST", page="/admin", **kw):
        if body is not None:
            kw["json"] = body
        return self.c.open(url, method=method, headers={"X-CSRFToken": self.token(page)}, **kw)


def admin():
    b = Browser()
    r = b.login("/admin/login", username=ADMIN, password=ADMIN_PW)
    check(r.status_code == 302 and r.location.endswith("/admin"), "admin could not log in")
    return b


def lecturer(username="lect1", password=LECT_PW):
    b = Browser()
    r = b.login("/lecturer/login", username=username, password=password)
    check(r.status_code == 302 and "/lecturer" in r.location, f"{username} could not log in")
    return b


def student(sid):
    b = Browser()
    r = b.login("/", student_id=sid, password=STUDENT_PW)
    check(r.status_code == 302 and r.location.endswith(f"/dashboard/{sid}"), "student could not log in")
    return b


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def expect(actual, wanted, what):
    check(actual == wanted, f"{what}: expected {wanted!r}, got {actual!r}")


def status(r, code):
    check(r.status_code == code, f"expected HTTP {code}, got {r.status_code}: {r.get_data(as_text=True)[:200]}")
    return r


def marks(quiz, assignment, final, absences, sems=(1, 2, 3)):
    return {f"Sem{n}_{s}_{f}": v for n in sems for s in ("Math", "Science", "English")
            for f, v in (("Quiz", quiz), ("Assignment", assignment), ("FinalExam", final), ("Absences", absences))}


def full(b, sid):
    return status(b.get(f"/api/students/{sid}/full"), 200).get_json()["student"]


def upload(b, content, section, filename="class.csv"):
    return b.send("/api/sections/upload", page="/lecturer", content_type="multipart/form-data",
                  data={"section_name": section, "current_semester": "3",
                        "csv_file": (io.BytesIO(content), filename)})


def section_id(name):
    with edu.app.app_context():
        return edu.ClassSection.query.filter_by(section_name=name).first().id


def predict_form(quiz, assignment, final, absences):
    return {f"{k}_{f}": v for k in ("math", "sci", "eng")
            for f, v in (("quiz", quiz), ("assn", assignment), ("final", final), ("abs3", absences))} | {
            "study_hours": 10, "gender": "Female", "ethnicity": "Malay", "education": "Diploma", "method": "Mixed"}


def add_student(b, sid, **fields):
    return b.send("/api/students/add", {"student_id": sid, "section_id": section_id("Default Section"), **fields})


def create_lecturer(username):
    return status(admin().send("/api/admin/lecturers", {
        "username": username, "full_name": f"Test {username}", "password": LECT_PW}), 200)


def labelled_csv(n):
    """A class list of n students with known results, built from the sample list."""
    source = [r for r in csv.DictReader(io.StringIO(SAMPLE.read_text(encoding="utf-8-sig"))) if r["Sem1_Math_Quiz"]]
    rows = []
    for i in range(n):
        r = dict(source[i % len(source)])
        r["StudentID"], r["Email"] = f"LAB{i + 1:03d}", f"lab{i + 1}@example.test"
        r["PredictionLabel"] = "Safe" if float(r["Sem3_Math_FinalExam"]) >= 25 else "At-Risk"
        rows.append(r)
    out = io.StringIO()
    w = csv.DictWriter(out, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def live_stats(b):
    return status(b.get("/api/live-stats"), 200).get_json()


def manual_prediction(form):
    """Run /predict as admin; returns (admin, page, entries added to the live feed)."""
    a = admin()
    before = live_stats(a)["total"]
    r = status(a.c.post("/predict", data={**form, "csrf_token": a.token("/predict")}), 200)
    return a, r.get_data(as_text=True), live_stats(a)["total"] - before


TESTS = []


def case(title, expected):
    """Register a test. The function returns what actually happened, for the results table."""
    def add(fn):
        TESTS.append((f"T{len(TESTS) + 1:02d}", title, expected, fn))
        return fn
    return add


# ---------------------------------------------------------------- the 24 test cases
@case("Student login with a valid ID and password", "Personal dashboard opens")
def _():
    r = status(student("1001").get("/dashboard/1001"), 200)
    check(b"1001" in r.data, "student ID not on the dashboard")
    return "Redirected to /dashboard/1001; dashboard returned 200"


@case("Student login with a wrong password", "Login refused with an error message")
def _():
    b = Browser()
    r = status(b.login("/", student_id="1001", password="wrong"), 200)
    check(b"Incorrect Student ID or password" in r.data, "no error message")
    with b.c.session_transaction() as s:
        check("student_id" not in s, "a session was created")
    return "Error message shown; no session created"


@case("Student opens another student's dashboard", "Access refused")
def _():
    r = status(student("1001").get("/dashboard/1002"), 302)
    expect(r.location, "/", "redirect")
    return "Redirected to the homepage"


@case("Student opens the admin dashboard", "Access refused")
def _():
    status(student("1001").get("/admin"), 302)
    return "Blocked (HTTP 302)"


@case("Form submitted without a CSRF token", "Request rejected")
def _():
    a = admin()
    status(a.c.post("/api/students/add", json={"student_id": "NOCSRF"}), 400)
    status(a.get("/api/students/NOCSRF/full"), 404)
    return "Add-student request rejected with HTTP 400; nothing saved"


@case("Admin login with a wrong password", "Login refused with an error message")
def _():
    b = Browser()
    r = status(b.login("/admin/login", username=ADMIN, password="wrong-password"), 200)
    check(b"Invalid username or password" in r.data, "no error message")
    status(b.get("/admin"), 302)
    return "Error message shown"


@case("Admin views and filters all students", "All records listed; filter returns only the chosen risk level")
def _():
    a = admin()
    total = status(a.get("/api/students"), 200).get_json()["total"]
    high, page = 0, 1
    while True:
        d = status(a.get(f"/api/students?risk=High%20Risk&page={page}"), 200).get_json()
        check(all(s["risk_level"] == "High Risk" for s in d["students"]), "filter returned another risk level")
        high += len(d["students"])
        if page * d["per_page"] >= d["total"]:
            break
        page += 1
    with edu.app.app_context():
        expect(total, edu.Student.query.count(), "students listed")
        expect(high, edu.Prediction.query.filter_by(risk_level="High Risk").count(), "High Risk students")
    return f"{total:,} students listed; {high} High Risk after filtering"


@case("Admin adds a student with marks and absences", "Record saved; CGPA, attendance and grades calculated")
def _():
    a = admin()
    status(add_student(a, "ADD1", **marks(15, 30, 30, 2)), 200)
    s = full(a, "ADD1")
    # 75/100 is an A- (3.67); 2 absences of 14 is 85.7%
    expect((s["AvgCGPA"], s["OverallAttendancePct"]), (3.67, 85.7), "CGPA and attendance")
    with edu.app.app_context():
        rows = edu.Assessment.query.filter_by(student_id="ADD1").all()
        expect(len(rows), 9, "assessment rows")
        expect({r.grade for r in rows}, {"A-"}, "grades")
    return (f"Saved with {len(rows)} assessment rows; average CGPA {s['AvgCGPA']:.2f}, "
            f"attendance {s['OverallAttendancePct']}%")


@case("Admin adds a student ID that already exists", "Duplicate refused")
def _():
    error = status(add_student(admin(), "1001"), 400).get_json()["error"]
    check("already exists" in error, "unclear message")
    return error


@case("Risk prediction for a newly added weak student", "System generates a risk probability and level")
def _():
    a = admin()
    status(add_student(a, "WEAK1", **marks(5, 10, 10, 8)), 200)
    s = full(a, "WEAK1")
    expect((s["PredictionLabel"], s["RiskLevel"]), ("At-Risk", "High Risk"), "prediction")
    return f"Model predicts {s['PredictionLabel']}, {s['RiskLevel']}, {s['RiskProbability']}% risk probability"


@case("Admin edits a student and raises the risk level", "Record updated; risk level recalculated")
def _():
    a = admin()
    status(add_student(a, "EDIT1", **marks(18, 36, 36, 0)), 200)
    before = full(a, "EDIT1")
    status(a.send("/api/students/update/EDIT1", marks(5, 10, 10, 8)), 200)
    after = full(a, "EDIT1")
    expect((before["RiskLevel"], after["RiskLevel"]), ("Low Risk", "High Risk"), "risk before and after")
    return f"Updated; risk recalculated from Low Risk to High Risk ({after['RiskProbability']}%)"


@case("Admin deletes a student", "Student and all related records removed")
def _():
    a = admin()
    status(add_student(a, "DEL1", **marks(15, 30, 30, 2)), 200)
    status(a.send("/api/students/DEL1/interventions", {"action_type": "Meeting", "notes": "x"}), 200)
    tables = (edu.Student, edu.Assessment, edu.AttendanceRecord, edu.Prediction, edu.Intervention)

    def counts():
        with edu.app.app_context():
            return [t.query.filter_by(student_id="DEL1").count() for t in tables]
    expect(counts(), [1, 9, 9, 1, 1], "records before")
    status(a.send("/api/students/delete/DEL1", method="DELETE"), 200)
    expect(counts(), [0, 0, 0, 0, 0], "records after")
    return "Student, marks, attendance, prediction and interventions deleted; no records left behind"


@case("Admin imports students from a CSV file", "New students added; existing IDs skipped")
def _():
    a = admin()
    d = status(a.send("/api/students/import", content_type="multipart/form-data", data={
        "file": (io.BytesIO(b"StudentID,Age\nIMP1,20\nIMP2,21\n1001,22\n"), "students.csv")}), 200).get_json()
    expect((d["imported"], d["skipped"]), (2, 1), "imported and skipped")
    status(a.get("/api/students/IMP1/full"), 200)
    return d["message"]


@case("Admin creates a lecturer account", "Account created and can log in")
def _():
    create_lecturer("lect1")
    status(lecturer("lect1").get("/lecturer"), 200)
    return "Account created; lecturer login succeeded"


@case("Lecturer uploads a labelled class CSV", "Section created, students added and section model trained")
def _():
    d = status(upload(lecturer("lect1"), labelled_csv(30), "T1"), 200).get_json()
    expect(d["students_loaded"], 30, "students loaded")
    check("Trained XGBoost" in d["message"], f"no model trained: {d['message']}")
    check(any((work / "model" / "sections").glob("*.pkl")), "model file not saved")
    return d["message"]


@case("Lecturer uploads a class CSV without risk labels", "System predicts the risk of each student with marks")
def _():
    b = lecturer("lect1")
    d = status(upload(b, SAMPLE.read_bytes(), "T2"), 200).get_json()
    expect((d["students_loaded"], d["pending"]), (15, 3), "loaded and not predicted")
    check(full(b, "DEMO001")["PredictionLabel"] in ("Safe", "At-Risk"), "student with marks not predicted")
    expect(full(b, "DEMO013")["RiskLevel"], "Not Predicted", "student without marks")
    return ("Upload accepted: 15 students added. Risk predicted for the 12 with marks; "
            "the 3 without marks shown as Not Predicted")


@case("Lecturer opens a student from another lecturer's section", "Access refused")
def _():
    create_lecturer("lect2")
    b = lecturer("lect2")
    status(b.get("/dashboard/DEMO001"), 403)
    status(b.get("/api/students/DEMO001/full"), 403)
    return "Refused with HTTP 403"


@case("Lecturer records and resolves an intervention", "Action saved, listed and updated")
def _():
    b = lecturer("lect1")
    r = b.send("/api/students/DEMO012/interventions",
               {"action_type": "Meeting", "notes": "Discuss absences"}, page="/lecturer")
    row = status(r, 200).get_json()["interventions"][0]
    expect((row["notes"], row["status"]), ("Discuss absences", "Open"), "saved record")
    listed = b.get("/api/interventions").get_json()["interventions"]
    check(row["id"] in [i["id"] for i in listed], "not in the case list")
    status(b.send(f"/api/interventions/{row['id']}", {"status": "Resolved"}, page="/lecturer"), 200)
    after = b.get("/api/students/DEMO012/interventions").get_json()["interventions"][0]
    expect(after["status"], "Resolved", "status after update")
    return "Saved as Open, then updated to Resolved"


@case("Deactivated lecturer keeps using the system", "Lecturer is signed out on the next request")
def _():
    a, b = admin(), lecturer("lect2")
    status(b.get("/lecturer"), 200)
    lid = next(x["id"] for x in a.get("/api/admin/lecturers").get_json()["lecturers"] if x["username"] == "lect2")
    status(a.send(f"/api/admin/lecturers/{lid}/status", {"is_active": False}), 200)
    r = status(b.get("/lecturer"), 302)
    check(r.location.endswith("/lecturer/login"), "not sent to the login page")
    r = Browser().login("/lecturer/login", username="lect2", password=LECT_PW)
    check(b"has been deactivated" in status(r, 200).data, "login not refused with a message")
    return "Signed out; next login refused with a message"


@case("Manual prediction with strong Semester 3 marks", "Low Risk result shown and logged")
def _():
    a, page, added = manual_prediction(predict_form(18, 36, 36, 0))
    latest = live_stats(a)["recent"][0]
    expect((latest["risk_level"], added), ("Low Risk", 1), "logged result")
    check(f"{latest['risk_probability']}%" in page and "Low Risk" in page, "result not shown on the page")
    return f"Low Risk, {latest['risk_probability']}% risk probability"


@case("Manual prediction with weak Semester 3 marks", "High Risk result shown and logged")
def _():
    a, page, added = manual_prediction(predict_form(5, 10, 10, 8))
    stats = live_stats(a)
    latest = stats["recent"][0]
    expect((latest["risk_level"], added), ("High Risk", 1), "logged result")
    check(f"{latest['risk_probability']}%" in page and "High Risk" in page, "result not shown on the page")
    return f"High Risk, {latest['risk_probability']}% risk probability; {stats['total']} entries in the live feed"


@case("Manual prediction with an out-of-range mark (quiz 500/20)", "Input rejected by the server")
def _():
    message = "Semester 3 Math quiz must be between 0 and 20 (got 500)."
    _, page, added = manual_prediction({**predict_form(18, 36, 36, 0), "math_quiz": 500})
    check(message in page, "no error message")
    expect(added, 0, "predictions logged")
    return f'Rejected: "{message}" No prediction logged'


@case("AI advisor when Gemini is not configured", "Clear message instead of a crash")
def _():
    r = student("1001").send("/api/chat", {"student_id": "1001", "message": "hi"}, page="/dashboard/1001")
    # Opening "/" would sign the student out, so the token page is the dashboard
    check("AI chat is not configured" in status(r, 503).get_json()["error"], "unclear message")
    return "Message shown: AI chat is not configured"


@case("Dashboard response time with 2,392 students", "Under 3 seconds")
def _():
    a, times = admin(), []
    for _ in range(10):
        t = time.perf_counter()
        status(a.get("/admin"), 200)
        times.append(time.perf_counter() - t)
    with edu.app.app_context():
        total = edu.Student.query.count()
    check(total >= 2392, f"only {total} students in the database")
    check(max(times) < 3, f"slowest load took {max(times):.2f} s")
    return (f"{sum(times) / len(times):.2f} s on average for the page over {len(times)} loads "
            f"(slowest {max(times):.2f} s, {total:,} students at this point)")


# ---------------------------------------------------------------- run
def main():
    start = time.time()
    edu.init_db()
    rows = []
    for tid, title, expected, fn in TESTS:
        try:
            result, actual = "Pass", fn()
        except Exception as e:
            result, actual = "Fail", f"{type(e).__name__}: {e}"
        rows.append([tid, title, expected, actual, result])
        print(f"{result}  {tid}  {title}\n           {actual}", flush=True)
    failed = sum(r[-1] == "Fail" for r in rows)
    with open(RESULTS, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["No.", "Test case", "Expected result", "Actual result", "Status"])
        w.writerows(rows)
    print(f"\n{len(rows) - failed} of {len(rows)} passed, {failed} failed, {time.time() - start:.0f}s")
    print(f"Results: {RESULTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        with edu.app.app_context():
            db.session.remove()
            db.engine.dispose()
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(code)
