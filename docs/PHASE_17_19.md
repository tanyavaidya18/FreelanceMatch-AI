# Phase 17 (chatbot) and Phase 19 (writing assistant)

## Chatbot (`chatbot_bp`, `/chatbot`)
- `POST /chatbot/message` (JSON `{message, context?:{project_id}}`, CSRF header via `FM.api`, 30/min, max 500 chars), `GET /chatbot/history`, `POST /chatbot/clear`.
- Pipeline: `services/chatbot_service.py` parses intent and entities offline (budget: ₹/Rs/INR/$/USD, k, lakh), retrieves from the database, composes the reply. Listings, prices and ids always come from the DB.
- Intents: find projects/jobs, recommend projects, find freelancers (client), recommend freelancers, skill gap, explain score/compatibility, skills to learn, career guidance, profile tips, FAQ, write description, suggest skills, budget (uses `budget_service.estimate` if present, otherwise a labelled platform-median baseline).
- Currency: platform projects are INR, `api_jobs` are USD and shown with an approximate INR conversion plus a rate note.
- LLM (`services/llm_service.py`): `AI_PROVIDER=none|gemini|openai`, keys from env only (`GEMINI_API_KEY`, `OPENAI_API_KEY`), timeout `AI_TIMEOUT_SECONDS`. It only rephrases retrieved facts or answers open career questions; timeout/HTTP error/429/empty falls back to rules. Prompts are scrubbed of e-mails, phones and password-like strings. Needs external credentials; without them everything runs offline.
- Collection `chatbot_history`: user_id, role, text (scrubbed), intent, provider, used_fallback, error_kind, result_ids, project_id.
- Widget: `templates/partials/chatbot_widget.html` (hidden for ADMIN), `static/js/chatbot.js`, `static/css/chatbot.css`. Cards are rendered with `textContent`.
- Authorisation: clients only resolve their own projects; freelancers appear with public fields only.

## Writing assistant (`assistant_bp`, `/assistant/`)
- Freelancer tools: proposal, cover letter, improve bio, proposal feedback (rule-based), portfolio description. Client tools: project description, requirements, skills list, improve posting, interview questions. Tones: professional, friendly, concise, detailed.
- Freelancer text uses only profile facts; `check_claims` flags unsupported years, certifications, degrees, awards and skills. Templates never leave placeholders. The UI states the origin (provider or template).
- `POST /assistant/generate` (15/min), `/save`, `GET /saved`, `POST /saved/<id>/delete`; collection `saved_content` (index user_id+created_at, owner-only access).
- "Use in application form" opens `applications.apply?draft=<id>`; the owner's draft pre-fills the proposal box (small edit in `routes/applications.py`). Nothing is submitted automatically.

## Limitations
- Intent parsing is keyword based; unusual phrasing falls to "unknown" (or the LLM when configured).
- "Remote" is matched by text in title/description/location; the dataset has no explicit remote flag.
- Hourly dataset jobs are matched on `hourly_low` against budget limits, which is a rough comparison.
- `hybrid_service` and `budget_service` are used when present; otherwise existing services are used.
- Rate limits are per process.
