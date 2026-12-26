from django.urls import path
from . import views

urlpatterns = [
    # Common / Auth (1 - 3 + logout)
    path("", views.home, name="home"),
    path("register/", views.register_view, name="register"),
    path("login/", views.portal_login_view, name="portal_login"),
    path("logout/", views.portal_logout_view, name="portal_logout"),

    # Student Pages (4 - 10)
    path("student/dashboard/", views.student_dashboard, name="student_dashboard"),
    path("student/analytics/", views.student_analytics, name="student_analytics"),
    path("student/assistant/", views.student_assistant, name="student_assistant"),
    path("student/quizzes/", views.student_quizzes, name="student_quizzes"),
    path(
        "student/quizzes/<int:quiz_id>/result/",
        views.student_quiz_result,
        name="student_quiz_result",
    ),
    path("student/roadmap/", views.student_roadmap, name="student_roadmap"),
    path("student/documents/", views.student_documents, name="student_documents"),

    # Teacher Pages (11 - 14)
    path("teacher/dashboard/", views.teacher_dashboard, name="teacher_dashboard"),
    path("teacher/students/", views.teacher_students, name="teacher_students"),
    path(
        "teacher/students/<int:student_id>/",
        views.teacher_student_detail,
        name="teacher_student_detail",
    ),
    path("teacher/quizzes/", views.teacher_quizzes, name="teacher_quizzes"),

    # Legacy / Backward-Compatible Routes
    path("dashboard/", views.dashboard, name="dashboard"),
    path("quiz/", views.quiz_view, name="quiz"),
]