import os
from pathlib import Path

from google import genai


def _load_env_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key.strip()
    env_path = Path(__file__).resolve().parents[2] / "data_and_models" / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _offline_roadmap(
    subject: str,
    study_hours: float,
    attendance: float,
    assignments: float,
    exam_score: float,
    target_score: float,
    days: int,
) -> str:
    days = max(1, min(int(days or 7), 30))
    gap = max(0.0, target_score - exam_score)
    lines = [
        f"7-Day Study Roadmap (Offline Demo Mode) — Focus: {subject or 'Core Topics'}",
        f"Current Score: {exam_score}% | Target: {target_score}% (Gap: {gap:.1f}%)",
        f"Baseline: {study_hours}h/day study, {attendance}% attendance, {assignments}% assignments",
        "",
    ]
    for d in range(1, days + 1):
        if d % 7 == 0:
            focus = "Full mock test + weak-area revision"
        elif d % 2 == 1:
            focus = f"Core concepts & notes on {subject}"
        else:
            focus = "Practice problems, past papers & assignment catch-up"
        lines.append(f"Day {d}: {focus}")
    return "\n".join(lines)


def generate_study_roadmap_agent(
    subject: str,
    study_hours: float,
    attendance: float,
    assignments: float,
    exam_score: float,
    target_score: float = 80,
    days: int = 7,
) -> str:
    api_key = _load_env_key()
    model_name = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

    prompt = (
        f"Create a {days}-day study roadmap for {subject}. "
        f"Study hours: {study_hours}, attendance: {attendance}%, "
        f"assignments: {assignments}%, current score: {exam_score}%, target: {target_score}%."
    )

    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text
        except Exception:
            pass

    return _offline_roadmap(
        subject=subject,
        study_hours=study_hours,
        attendance=attendance,
        assignments=assignments,
        exam_score=exam_score,
        target_score=target_score,
        days=days,
    )