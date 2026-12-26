import csv
from pathlib import Path

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.models import User
from django.core.files.storage import FileSystemStorage
from django.db.models import Avg
from django.http import HttpResponse
from django.shortcuts import redirect, render

from .ai_engines.agent_engine import generate_study_roadmap_agent
from .ai_engines.dl_engine import predict_document_or_handwriting
from .ai_engines.genai_engine import generate_study_output
from .ai_engines.ml_engine import run_eda_and_train
from .models import QuizAttempt, UserProfile

QUIZ_QUESTIONS = [
    {
        "id": "q1",
        "q": "Which step cleans missing values and checks correlations before ML training?",
        "options": ["EDA", "DNS", "CSS", "FTP"],
        "answer": "EDA",
    },
    {
        "id": "q2",
        "q": "Which approach calls external functions/tools to build a multi-step roadmap?",
        "options": ["Static HTML", "Agentic AI", "Raw CSV", "Cron Only"],
        "answer": "Agentic AI",
    },
    {
        "id": "q3",
        "q": "Which file format is commonly used for Keras/TensorFlow DL weights?",
        "options": [".h5", ".mp3", ".css", ".ico"],
        "answer": ".h5",
    },
]


def get_user_role(user):
    if not user.is_authenticated:
        return None
    if user.is_superuser:
        return "teacher"
    profile, _ = UserProfile.objects.get_or_create(user=user)
    return profile.role


def is_teacher(user):
    return user.is_active and (user.is_staff or get_user_role(user) == "teacher")


def _data_paths():
    base_dir = Path(getattr(settings, "BASE_DIR", Path(__file__).resolve().parents[2]))
    data_dir = base_dir / "data_and_models"
    return {
        "base_dir": base_dir,
        "data_dir": data_dir,
        "csv_path": data_dir / "students.csv",
        "dl_path": data_dir / "dl_model.h5",
        "env_path": data_dir / ".env",
    }


def _load_students_records(csv_path):
    records = []
    score_sum = 0.0
    at_risk_count = 0

    if not csv_path.exists():
        return records, 0.0, 0

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            try:
                hours = float(row.get("study_hours", 0) or 0)
            except ValueError:
                hours = 0.0
            try:
                attendance = float(row.get("attendance", 0) or 0)
            except ValueError:
                attendance = 0.0
            try:
                assignments = float(row.get("assignments", 0) or 0)
            except ValueError:
                assignments = 0.0
            try:
                score = float(row.get("exam_score", 0) or 0)
            except ValueError:
                score = 0.0

            is_risk = score < 50
            if is_risk:
                at_risk_count += 1
            score_sum += score

            weak_topics = []
            if attendance < 75:
                weak_topics.append("Attendance")
            if assignments < 60:
                weak_topics.append("Assignments")
            if score < 50:
                weak_topics.append("Exam Prep")

            records.append({
                "id": idx,
                "name": row.get("name") or f"Student #{idx}",
                "study_hours": hours,
                "attendance": attendance,
                "assignments": assignments,
                "score": score,
                "exam_score": score,
                "risk": "At Risk" if is_risk else "On Track",
                "weak_topics": ", ".join(weak_topics) if weak_topics else "None",
            })

    return records, score_sum, at_risk_count


def _load_ml_models(csv_path):
    eda_summary = None
    reg = clf = None
    error = None

    if csv_path.exists():
        try:
            eda_summary, reg, clf = run_eda_and_train(csv_path)
        except Exception as exc:
            error = f"EDA/ML error: {exc}"

    return eda_summary, reg, clf, error


# -------------------- Common Pages --------------------

def home(request):
    paths = _data_paths()
    eda_summary, _, _, error = _load_ml_models(paths["csv_path"])
    return render(request, "index.html", {"eda_summary": eda_summary, "error": error})


def dashboard(request):
    return home(request)


def register_view(request):
    error = None
    form_data = {"username": "", "email": "", "role": "student"}

    if request.method == "POST":
        username = (request.POST.get("username") or "").strip()
        email = (request.POST.get("email") or "").strip()
        password = request.POST.get("password") or ""
        confirm = request.POST.get("confirm_password") or password
        role = (request.POST.get("role") or "student").strip().lower()
        if role not in ("student", "teacher"):
            role = "student"

        form_data = {"username": username, "email": email, "role": role}

        if not username or not password:
            error = "Username aur password zaroori hain."
        elif request.POST.get("confirm_password") is not None and password != confirm:
            error = "Password aur Confirm Password match nahi kar rahe."
        elif User.objects.filter(username=username).exists():
            error = "Yeh username pehle se maujood hai."
        else:
            user = User.objects.create_user(username=username, email=email, password=password)
            if role == "teacher":
                user.is_staff = True
                user.save(update_fields=["is_staff"])

            profile, _ = UserProfile.objects.get_or_create(user=user)
            profile.role = role
            profile.save(update_fields=["role"])

            login(request, user)
            return redirect("teacher_dashboard" if role == "teacher" else "student_dashboard")

    return render(request, "register.html", {"error": error, "form_data": form_data})


def portal_login_view(request):
    if request.user.is_authenticated:
        return redirect("teacher_dashboard" if is_teacher(request.user) else "student_dashboard")

    error = None
    username = ""
    if request.method == "POST":
        username = (request.POST.get("username") or "").strip()
        password = request.POST.get("password") or ""
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            next_url = request.GET.get("next")
            if next_url:
                return redirect(next_url)
            return redirect("teacher_dashboard" if is_teacher(user) else "student_dashboard")
        error = "Ghalat username ya password."

    return render(request, "login.html", {"error": error, "username": username})


def portal_logout_view(request):
    logout(request)
    return redirect("portal_login")


# -------------------- Student Pages --------------------

def _build_dashboard_context(request, extra=None):
    paths = _data_paths()
    eda_summary, reg, clf, ml_error = _load_ml_models(paths["csv_path"])

    context = {
        "eda_summary": eda_summary,
        "prediction": None,
        "dl_result": None,
        "genai_output": None,
        "roadmap_agent": None,
        "error": ml_error,
    }
    if extra:
        context.update(extra)

    if request.method == "POST":
        action = request.POST.get("action")

        if action == "ml" and reg and clf:
            try:
                hours = float(request.POST.get("study_hours", 0) or 0)
                att = float(request.POST.get("attendance", 0) or 0)
                assign = float(request.POST.get("assignments", 0) or 0)
                row = [[hours, att, assign]]
                score = round(float(reg.predict(row)[0]), 1)
                risk = "At Risk" if int(clf.predict(row)[0]) == 1 else "On Track"
                context["prediction"] = {"score": score, "risk": risk}
            except Exception as exc:
                context["error"] = f"ML prediction error: {exc}"

        elif action == "dl" and request.FILES.get("doc_image"):
            try:
                upload = request.FILES["doc_image"]
                safe_name = Path(upload.name).name
                media_root = Path(settings.MEDIA_ROOT)
                media_root.mkdir(parents=True, exist_ok=True)
                fs = FileSystemStorage(location=media_root)
                saved = fs.save(safe_name, upload)
                context["dl_result"] = predict_document_or_handwriting(
                    media_root / saved, paths["dl_path"]
                )
            except Exception as exc:
                context["error"] = f"DL classification error: {exc}"

        elif action == "genai":
            mode = request.POST.get("mode", "Study Notes")
            prompt_text = (request.POST.get("prompt_text") or "").strip()
            if prompt_text:
                context["genai_output"] = generate_study_output(mode, prompt_text)

        elif action == "agent":
            try:
                subject = (request.POST.get("subject") or "General Studies").strip()
                hours = float(request.POST.get("study_hours", 0) or 0)
                att = float(request.POST.get("attendance", 0) or 0)
                assign = float(request.POST.get("assignments", 0) or 0)
                score = float(request.POST.get("exam_score", 0) or 0)
                target = float(request.POST.get("target_score", 80) or 80)
                days = int(request.POST.get("days", 7) or 7)
                context["roadmap_agent"] = generate_study_roadmap_agent(
                    subject=subject,
                    study_hours=hours,
                    attendance=att,
                    assignments=assign,
                    exam_score=score,
                    target_score=target,
                    days=days,
                )
            except Exception as exc:
                context["error"] = f"Agent error: {exc}"

    return context


@login_required(login_url="/login/")
def student_dashboard(request):
    if is_teacher(request.user) and not request.user.is_superuser:
        return redirect("teacher_dashboard")

    attempts = QuizAttempt.objects.filter(student=request.user).order_by("-created_at")[:10]
    context = _build_dashboard_context(request, {"attempts": attempts, "role": "student"})
    return render(request, "student/dashboard.html", context)


@login_required(login_url="/login/")
def student_analytics(request):
    paths = _data_paths()
    eda_summary, reg, clf, error = _load_ml_models(paths["csv_path"])
    prediction = None

    if request.method == "POST":
        try:
            hours = float(request.POST.get("study_hours", 0) or 0)
            att = float(request.POST.get("attendance", 0) or 0)
            assign = float(request.POST.get("assignments", 0) or 0)
            row = [[hours, att, assign]]
            if reg and clf:
                score = round(float(reg.predict(row)[0]), 1)
                risk = "At Risk" if int(clf.predict(row)[0]) == 1 else "On Track"
            else:
                score = round(min(100.0, 0.35 * att + 0.35 * assign + 5.0 * hours), 1)
                risk = "On Track" if score >= 65 else "At Risk"
            prediction = {"score": score, "risk": risk}
        except Exception as exc:
            error = f"ML prediction error: {exc}"

    return render(
        request,
        "student/analytics.html",
        {"eda_summary": eda_summary, "prediction": prediction, "error": error},
    )


@login_required(login_url="/login/")
def student_assistant(request):
    genai_output = None
    error = None

    if request.method == "POST":
        mode = request.POST.get("mode", "Study Notes")
        prompt_text = (request.POST.get("prompt_text") or "").strip()
        if not prompt_text:
            error = "Topic ya notes enter karein."
        else:
            try:
                genai_output = generate_study_output(mode, prompt_text)
            except Exception as exc:
                error = f"GenAI error: {exc}"

    return render(
        request,
        "student/assistant.html",
        {"genai_output": genai_output, "error": error},
    )


@login_required(login_url="/login/")
def student_quizzes(request):
    if request.method == "POST":
        topic = (request.POST.get("topic") or "AI & Data Science").strip()
        correct = 0
        breakdown = []

        for item in QUIZ_QUESTIONS:
            selected = request.POST.get(item["id"]) or "Not Answered"
            if selected == item["answer"]:
                correct += 1
            breakdown.append({
                "question": item["q"],
                "selected": selected,
                "correct": item["answer"],
            })

        score = round((correct / len(QUIZ_QUESTIONS)) * 100.0, 1)
        attempt = QuizAttempt.objects.create(
            student=request.user,
            topic=topic,
            score=score,
            total=100.0,
        )
        request.session[f"quiz_result_{attempt.id}"] = {
            "topic": topic,
            "score": score,
            "total": len(QUIZ_QUESTIONS),
            "correct": correct,
            "breakdown": breakdown,
        }
        return redirect("student_quiz_result", quiz_id=attempt.id)

    quizzes = [
        {
            "id": 1,
            "title": "AI & Data Science Readiness Quiz",
            "topic": "AI & Data Science",
            "questions": {"all": QUIZ_QUESTIONS},
        }
    ]
    attempts = QuizAttempt.objects.filter(student=request.user).order_by("-created_at")[:10]
    return render(
        request,
        "student/quiz_list.html",
        {"quizzes": quizzes, "attempts": attempts},
    )


@login_required(login_url="/login/")
def student_quiz_result(request, quiz_id):
    session_data = request.session.get(f"quiz_result_{quiz_id}")
    attempt_obj = QuizAttempt.objects.filter(id=quiz_id, student=request.user).first()

    if session_data:
        attempt = {
            "topic": session_data["topic"],
            "score": session_data["score"],
            "total": session_data["total"],
        }
        breakdown = session_data.get("breakdown", [])
    elif attempt_obj:
        attempt = {
            "topic": attempt_obj.topic,
            "score": attempt_obj.score,
            "total": attempt_obj.total,
        }
        breakdown = []
    else:
        attempt = None
        breakdown = []

    return render(
        request,
        "student/quiz_result.html",
        {"attempt": attempt, "breakdown": breakdown},
    )


@login_required(login_url="/login/")
def student_roadmap(request):
    roadmap_agent = None
    error = None

    if request.method == "POST":
        try:
            subject = (request.POST.get("subject") or "General Studies").strip()
            hours = float(request.POST.get("study_hours", 0) or 0)
            att = float(request.POST.get("attendance", 0) or 0)
            assign = float(request.POST.get("assignments", 0) or 0)
            score = float(request.POST.get("exam_score", 0) or 0)
            target = float(request.POST.get("target_score", 80) or 80)
            days = int(request.POST.get("days", 7) or 7)
            roadmap_agent = generate_study_roadmap_agent(
                subject=subject,
                study_hours=hours,
                attendance=att,
                assignments=assign,
                exam_score=score,
                target_score=target,
                days=days,
            )
        except Exception as exc:
            error = f"Agent error: {exc}"

    return render(
        request,
        "student/roadmap.html",
        {"roadmap_agent": roadmap_agent, "error": error},
    )


@login_required(login_url="/login/")
def student_documents(request):
    paths = _data_paths()
    dl_result = None
    error = None

    if request.method == "POST":
        upload = request.FILES.get("doc_image")
        doc_text = (request.POST.get("doc_text") or "").strip()
        subject_hint = (request.POST.get("subject_hint") or "").strip()

        if upload:
            try:
                safe_name = Path(upload.name).name
                media_root = Path(settings.MEDIA_ROOT)
                media_root.mkdir(parents=True, exist_ok=True)
                fs = FileSystemStorage(location=media_root)
                saved = fs.save(safe_name, upload)
                dl_result = predict_document_or_handwriting(
                    media_root / saved, paths["dl_path"]
                )
            except Exception as exc:
                error = f"DL classification error: {exc}"
        elif doc_text:
            label = subject_hint or "Subject Notes / Text Document"
            dl_result = f"Text Classification ({label}): {doc_text[:200]}"
        else:
            error = "Document file upload karein ya text paste karein."

    return render(
        request,
        "student/documents.html",
        {"dl_result": dl_result, "error": error},
    )


# -------------------- Teacher Pages --------------------

@login_required(login_url="/login/")
@user_passes_test(is_teacher, login_url="/login/")
def teacher_dashboard(request):
    paths = _data_paths()
    csv_path = paths["csv_path"]

    if request.GET.get("export") == "csv" and csv_path.exists():
        response = HttpResponse(csv_path.read_bytes(), content_type="text/csv; charset=utf-8")
        response["Content-Disposition"] = 'attachment; filename="students.csv"'
        return response

    message = None
    if request.method == "POST":
        study_hours = (request.POST.get("study_hours") or "").strip()
        attendance = (request.POST.get("attendance") or "").strip()
        assignments = (request.POST.get("assignments") or "").strip()
        exam_score = (request.POST.get("exam_score") or "").strip()

        if study_hours and attendance and assignments and exam_score:
            paths["data_dir"].mkdir(parents=True, exist_ok=True)
            file_exists = csv_path.exists() and csv_path.stat().st_size > 0
            with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["study_hours", "attendance", "assignments", "exam_score"])
                writer.writerow([study_hours, attendance, assignments, exam_score])
            message = "Naya student record students.csv mein save ho gaya hai."

    students_data, score_sum, at_risk_count = _load_students_records(csv_path)
    total_students = len(students_data)
    avg_score = round(score_sum / total_students, 2) if total_students else 0

    registered_students = UserProfile.objects.filter(role="student").select_related("user")
    student_progress = []
    for sp in registered_students:
        qs = QuizAttempt.objects.filter(student=sp.user)
        avg_q = qs.aggregate(avg=Avg("score"))["avg"]
        student_progress.append({
            "username": sp.user.username,
            "email": sp.user.email,
            "quiz_count": qs.count(),
            "avg_quiz": round(avg_q, 1) if avg_q is not None else "N/A",
            "status": "Needs Support" if (avg_q is not None and avg_q < 50) else "On Track",
        })

    recent_quizzes = QuizAttempt.objects.select_related("student").order_by("-created_at")[:15]
    quiz_count = QuizAttempt.objects.count()
    chart_summary = (
        f"Total Records: {total_students} | Avg Score: {avg_score} | At-Risk: {at_risk_count}"
    )

    context = {
        "students_data": list(reversed(students_data)),
        "total_students": total_students,
        "avg_score": avg_score,
        "at_risk_count": at_risk_count,
        "quiz_count": quiz_count,
        "chart_summary": chart_summary,
        "dl_ready": paths["dl_path"].exists(),
        "genai_ready": paths["env_path"].exists(),
        "message": message,
        "recent_quizzes": recent_quizzes,
        "student_progress": student_progress,
    }
    return render(request, "teacher/dashboard.html", context)


@login_required(login_url="/login/")
@user_passes_test(is_teacher, login_url="/login/")
def teacher_students(request):
    paths = _data_paths()
    students, _, _ = _load_students_records(paths["csv_path"])
    return render(request, "teacher/students.html", {"students": students})


@login_required(login_url="/login/")
@user_passes_test(is_teacher, login_url="/login/")
def teacher_student_detail(request, student_id):
    paths = _data_paths()
    students, _, _ = _load_students_records(paths["csv_path"])
    student = next((s for s in students if s["id"] == student_id), None)
    plan_output = None

    if student:
        plan_output = generate_study_roadmap_agent(
            subject=student["weak_topics"],
            study_hours=student["study_hours"],
            attendance=student["attendance"],
            assignments=student["assignments"],
            exam_score=student["score"],
            target_score=75,
            days=7,
        )

    return render(
        request,
        "teacher/student_detail.html",
        {"student": student, "plan_output": plan_output},
    )


@login_required(login_url="/login/")
@user_passes_test(is_teacher, login_url="/login/")
def teacher_quizzes(request):
    message = ai_mcqs = error = None

    if request.method == "POST":
        action = (request.POST.get("action") or request.POST.get("mode") or "manual").strip()
        topic = (
            request.POST.get("topic")
            or request.POST.get("ai_topic")
            or "AI & Data Science"
        ).strip()

        if action in ("ai", "ai_mcqs"):
            count = request.POST.get("count", "5")
            try:
                ai_mcqs = generate_study_output("MCQs", f"Generate {count} MCQs on {topic}")
            except Exception as exc:
                error = f"AI MCQ generation error: {exc}"
        else:
            title = (request.POST.get("title") or topic).strip()
            question = (request.POST.get("question") or request.POST.get("prompt") or "").strip()
            if title and question:
                message = f"Quiz '{title}' ({topic}) saved."
            else:
                error = "Title aur question zaroori hain."

    return render(
        request,
        "teacher/quizzes.html",
        {
            "message": message,
            "ai_mcqs": ai_mcqs,
            "ai_output": ai_mcqs,
            "error": error,
        },
    )


@login_required(login_url="/login/")
def quiz_view(request):
    return student_quizzes(request)