import os

from google import genai


def generate_study_output(mode: str, prompt_text: str) -> str:
    """Generates notes, MCQs, explanations, or summaries using Gemini with fallback."""
    topic = (prompt_text or "").strip()
    if not topic:
        return "Please enter a topic or question."

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return _fallback_study_output(mode, topic)

    mode_instructions = {
        "Study Notes": "Create concise, well-structured bulleted study notes with key definitions.",
        "MCQs": "Generate 5 multiple-choice questions with 4 options each and an answer key at the end.",
        "Simple Explanation": "Explain this concept in simple, beginner-friendly language with one real-world example.",
        "Summary": "Provide a short executive summary and 3 exam-revision takeaways.",
        "Q&A": "Answer the student's educational question clearly, step by step, with a brief recap.",
    }
    instruction = mode_instructions.get(mode, mode_instructions["Study Notes"])

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"{instruction}\n\nTopic/Query:\n{topic}",
        )
        return (response.text or "").strip() or _fallback_study_output(mode, topic)
    except Exception as exc:
        return f"{_fallback_study_output(mode, topic)}\n\n(Fallback note: Gemini API error - {exc})"


def _fallback_study_output(mode: str, topic: str) -> str:
    if mode == "MCQs":
        return (
            f"MCQs on {topic} (Offline Fallback):\n"
            f"1. Which best describes {topic}? A) Core concept  B) Unrelated syntax  C) Static asset  D) Network port\n"
            f"   Answer: A\n"
            f"2. When revising {topic}, what helps most? A) Skipping practice  B) Active recall & examples  C) Ignoring edge cases  D) Guessing\n"
            f"   Answer: B"
        )
    if mode == "Simple Explanation":
        return (
            f"Simple Explanation ({topic}):\n"
            f"Think of {topic} as a repeatable workflow: take clean input, apply the core rule, "
            f"and verify the output against expected results."
        )
    if mode == "Summary":
        return (
            f"Summary ({topic}):\n"
            f"- Focus on definitions, assumptions, and failure cases.\n"
            f"- Practice with 2-3 worked examples before exams."
        )
    return (
        f"Study Notes ({topic}):\n"
        f"- Definition & scope of {topic}\n"
        f"- Key formulas/components and trade-offs\n"
        f"- Common exam pitfalls & quick checklist"
    )