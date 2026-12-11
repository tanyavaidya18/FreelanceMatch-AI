# Build brief for module authors (internal; read fully before coding)

Project: /home/claude/fm  (Flask + MongoDB "FreelanceMatch", Phases 1-14 done and tested; we are adding Phases 15-24).
Never use /home/claude/orig. Never start a server. Never touch dataset/upwork-jobs.csv or write to `api_jobs`.

## Foundation already in place (read these files first, they are short)
- config.py (Config: UPLOAD_ROOT, MAX_UPLOAD_MB, SMTP_*, REQUIRE_EMAIL_VERIFICATION, GOOGLE_*, AI_PROVIDER/GEMINI_*/OPENAI_*, SEMANTIC_ENABLED, EMBEDDING_*, RECOMMENDATION_CACHE_TTL, DEFAULT_CURRENCY=INR, USD_TO_INR)
- utils/db.py (get_db(); tests use FM_DB_BACKEND=mongomock), utils/common.py (to_oid, clean_str/clean_text/clean_float/clean_int, split_list, serialize, json_error, utcnow, aware),
  utils/uploads.py (save_upload(file, kind, owner_id, context), @allow_uploads, delete_file, read_file_bytes), routes/files.py (authorised /files/<id>),
  utils/audit.py (audit(), log_activity()), utils/limiter.py (@rate_limit(name, limit, window), allow()), utils/emailer.py (send_email),
  utils/currency.py (dataset api_jobs are USD; platform projects are DEFAULT_CURRENCY=INR), utils/navigation.py (sidebar; endpoint-name contract, missing endpoints skipped),
  services/notification_service.py (notify(user_id, type, title, body, link), unread_count), services/safety_service.py (block/report), models/schemas.py (new collections, validators, indexes, status enums), utils/migrate.py, extensions.py (socketio), app.py (FEATURE_BLUEPRINTS: module -> blueprint var; DO NOT edit app.py).
- Existing code to REUSE (read before writing): routes/*.py, services/*.py, ml/skill_extractor.py, ml/preprocessing.py, ml/similarity.py, ml/model_utils.py, ml/evaluate_tfidf.py, utils/authz.py (login_required, role_required), utils/csrf.py (csrf_input() in templates; JSON uses header X-CSRF-Token), utils/security.py.
- UI: templates extend base.html and start their content block with {% include "_navbar.html" %}; use classes from static/css/app.css (fm-card, fm-stat, fm-stat-icon, fm-chip, fm-score-ring[data-pct], fm-empty, fm-page-head, fm-chart-box, fm-progress, fm-timeline, fm-kanban, fm-chat-*, fm-bot-*), Bootstrap 5, Font Awesome. JS: window.FM.toast(msg, kind), FM.api(url,{method,json|form}), FM.chart(canvasId, config) (Chart.js 4.4.3 from cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js loaded in {% block extra_scripts %}; check base.html for the block names). Render DB/user text with Jinja autoescape or textContent only. Accessible: labels on inputs, aria attributes, keyboard operable. Include empty states.
- Security rules: every query filters by the session user; role gates with the decorators; ids from URLs validated with to_oid; request values reach MongoDB only through clean_str/to_oid; POST needs CSRF; rate-limit AI/JSON endpoints.

## Test rules
tests/helpers.py: fresh_db(), make_client(csrf=True), logged_in_client(name,email,role), register(), login(), post_form(), post_json(), create_admin(). Tests use unittest, mongomock, NO network, never a real DB. Write tests/test_<area>.py, run `cd /home/claude/fm && python -m unittest tests.test_<area> -v`, fix until green, report counts truthfully (passed/failed/skipped). Also confirm `python -c "import app"` works.

## Rules for shared files
Other agents work concurrently. Only edit files you own. For pre-existing shared files make small targeted Edit calls after re-reading the file (never rewrite). Do not edit: app.py, base.html, _navbar.html, utils/navigation.py, static/css/app.css, requirements*.txt, README.md, config.py. Put feature CSS in static/css/<feature>.css and add it through {% block extra_head %}.
Docs: write docs/PHASE_<n>.md (what it does, routes, collections, env vars, limitations). Never fabricate metrics. Mark features that need external credentials.
Final reply: SHORT report (<=200 words): files, endpoint names, tests passed/failed/skipped, limitations.

## Cross-module contracts
- skillgap_service.analyze_gap(user_skills, required_skills) -> {matching, missing, match_percent,...}; skillgap_service.demand_stats()
- hybrid_service: recommend_projects_for_freelancer(user_id,k,mode,source), recommend_freelancers_for_project(project_id,k,mode), recommend_for_cold_start(user_id,k), explain(rec)
- budget_service.estimate(title, description, skills, project_type, category, country, currency) -> dict(low,mid,high,unit,converted,limitations,available)
- fraud_service: assess(...), screen_project(project), scan_projects(limit), scan_api_jobs(limit,skip), list_flags(status,source,page,per_page)->(items,total), get_flag, review_flag(flag_id, admin_id, decision, note), flag_counts()
- llm_service.generate(prompt, system=None, max_tokens=...) -> LLMResult(text, provider, used_fallback, error_kind)
- messaging_service.unread_total(user_id); endpoints messaging.inbox, messaging.start(user_id); notifications.center + GET /notifications/api/recent -> {items, unread}
- Endpoint names used by the sidebar: resume.index, skillgap.index, assistant.index, budget.index, workspace.index, messaging.inbox, notifications.center, reviews.mine, portfolio.manage, account.settings, admin_ai.flagged, admin_ai.reports, admin_ai.audit, admin.analytics_page, admin.evaluation_page
- Modules import each other lazily inside try/except ImportError when the sibling may not exist yet.
