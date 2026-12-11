# Prompt to finish FreelanceMatch Phases 15–24 (paste into a new Claude Code session)

You are continuing work on the Flask + MongoDB project in this folder (FreelanceMatch). Phases 1–14 are done and Phases 15–23
plus most of 24 B/C are implemented. FIRST read `docs/BUILD_BRIEF.md`, `docs/PHASE_*.md`, `docs/SECURITY.md`, then run
`python -m unittest discover -s tests -t .` (expected: 225 tests, all passing) and `python run_all_tests.py` (expected 319 passed,
8 DB-backed classes skipped without MongoDB). Do NOT modify `dataset/upwork-jobs.csv` or write to `api_jobs`. Do not start the
production server. Never fabricate metrics; report passed/failed/skipped honestly. Work in small steps (usage limits).

## What is already built (do not redo; only fix bugs)
Foundation (config, secure uploads, audit, notifications core, safety/blocks, migration `utils/migrate.py`, new app shell with
sidebar/dark mode/toasts/skeletons, CSP headers), Phase 15 resume analyzer, 16 semantic+hybrid recs (+ real proxy evaluation report),
17 chatbot, 18 skill gap, 19 writing assistant, 20 messaging (Socket.IO) + notifications, 21 profiles/portfolio/reviews,
22 workspace/milestones/Kanban, 23 budget model (real metrics in `reports/budget_model_evaluation.md`) + rule-based fraud
detection, 24B auth (email verify, OTP, reset, Google OAuth, account deletion, blocking) and 24C admin dashboards (written by an
agent that was cut off — REVIEW them carefully against `docs/PHASE_24_security_admin.md`).

## Remaining tasks
1. **Review Phase 24 B/C** (`routes/auth_extra.py`, `routes/account.py`, `routes/admin_ai.py`, `services/auth_token_service.py`,
   `oauth_service.py`, `account_service.py`, `admin_stats_service.py`, admin templates): confirm every feature in the spec works —
   admin stats from real data only, CSV export with formula-injection escaping, user growth chart, chatbot usage stats, flagged-job
   review, reported users, audit log, model-evaluation page. Fix gaps; add tests where missing.
2. **Premium UI (Phase 24A)**: rewrite `templates/index.html` as a modern SaaS landing page (hero, features, how-it-works, real counts
   from `counts` context only, CTA, footer; dark-mode safe; `fm-reveal` animations); restyle job cards, freelancer cards, filter bars
   (projects, freelancers, jobs) with classes from `static/css/app.css`; add skeleton loaders and empty-state SVGs where lists are
   empty; ensure forms have labels and keyboard focus; check mobile widths (360/768/1200 px) with Playwright screenshots.
3. **Integration checks**: a test asserting every module in `app.FEATURE_BLUEPRINTS` imports (none skipped); every sidebar endpoint in
   `utils/navigation.py` exists; no dead buttons/links (crawl all GET routes as each role); notification triggers fire for
   application status, hiring, milestones, reviews, deadlines; chatbot uses `hybrid_service`/`budget_service` when present.
4. **Performance (24D)**: confirm indexes (`python utils/migrate.py --dry-run`), pagination on all lists, no per-request model
   reloads, caches configurable; document memory use for a normal laptop.
5. **Deployment (24E)**: update `render.yaml` (Socket.IO works with the existing `gthread` worker + `simple-websocket`; add all env
   vars with `sync:false` for secrets), rewrite `.env.example` with every key in `config.py` (no real values), `gunicorn.conf.py`
   (keep 1 worker, more threads e.g. 8–50), `wsgi.py`, `.gitignore`, production logging, health check `/healthz`.
6. **Documentation**: rewrite `README.md` (install, env vars, DB init `python utils/init_db.py`, migration, ML training commands
   `python ml/train_model.py`, `python ml/build_embeddings.py`, `python ml/train_budget_model.py`, `python ml/evaluate_semantic.py`,
   running tests, Render + Atlas deployment guide); add `docs/ARCHITECTURE.md` (system + database diagrams, Mermaid or SVG),
   `docs/ML_WORKFLOW.md`, `docs/API_ROUTES.md` (generate from `app.url_map`), `docs/MODEL_EVALUATION_REPORT.md` (consolidate the
   three reports; label proxy vs real; sentence-transformers NOT evaluated in the sandbox — give the laptop command),
   `docs/FEATURE_CHECKLIST.md`, `docs/KNOWN_LIMITATIONS.md` (features needing credentials: Gemini/OpenAI, SMTP, Google OAuth).
   Remove `docs/BUILD_BRIEF.md` or rename to `docs/DEVELOPMENT_NOTES.md`.
7. **Responsive UI checklist test** (`tests/test_ui_checklist.py`: viewport meta, skip link, label/for on inputs, aria on icon buttons,
   no `|safe`, dark-mode tokens present).
8. **Final verification**: run all new tests + `python run_all_tests.py`; if MongoDB is available run the DB-backed classes too;
   confirm `sha256sum dataset/upwork-jobs.csv` is unchanged (original hash is in the repo history / user's copy); `python -m compileall`;
   then create ONE zip `FreelanceMatch_Advanced_Phases1-24.zip` (single top-level folder, exclude `__pycache__`, `*.pyc`, `venv`,
   `.env`, `instance/uploads`, `ml/artifacts/*` except `.gitkeep`) and list passed/failed/skipped separately.
