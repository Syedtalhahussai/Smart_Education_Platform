# EduPulse AI (Smart Education Platform)

Role-based Django and AI education platform with Student and Teacher workflows, quiz management, analytics, and resilient AI study roadmaps.

## Key Features
- **Role-Based Access:** Separate Student and Teacher dashboards, authentication, and navigation without legacy admin routes.
- **Quiz System:** Manual quiz creation, AI-assisted MCQ generation, submission grading, and attempt history.
- **AI Roadmap Fallback:** Uses `gemini-3.5-flash-lite` via `GEMINI_MODEL` with an offline 7-day roadmap fallback if the API fails or returns `404`.

## Project Structure
- `core/` — Project settings and root routing
- `platform_app/` — Views, URLs, templates, and AI engines (`agent_engine.py`, `genai_engine.py`, `ml_engine.py`, `dl_engine.py`)
- `data_and_models/` — Models/data artifacts (keep `.env` out of Git)
- `static/` & `media/` — Frontend assets and uploaded media

## Local Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
