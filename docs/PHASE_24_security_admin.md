# Phase 24 B and C - Advanced authentication & security, advanced admin dashboard

## B. Authentication and security

| Feature | Routes (endpoint) | Notes |
|---|---|---|
| Email verification | `GET/POST /auth/verify` (`auth_extra.verify`), `GET/POST /auth/verify/<token>` (`verify_link`), `POST /auth/verify/resend` | One email carries a link token AND a 6-digit code. The link page asks for a POST so mail scanners cannot consume it. |
| Forgot / reset password | `/auth/forgot`, `/auth/reset/<token>` | Same response whether or not the address exists; token valid 30 min, single use. |
| Login OTP (2-step) | `/auth/login-otp`; toggle in `POST /account/login-otp` | Password first, then an emailed code. Pending state is not a login. |
| Google sign-in | `/auth/google`, `/auth/google/callback`, `/auth/google/choose` | **Needs external credentials** (see below). Disabled (404) otherwise. |
| Account settings | `GET /account/settings` (`account.settings`) | change password, login OTP, privacy flags, blocked users, my reports, export, deletion |
| Safety | `POST /account/block/<id>`, `/account/unblock/<id>`, `/account/report/<id>` | CSRF, rate limited; reasons from `safety_service.REPORT_REASONS` |
| Export / delete | `GET /account/export`, `POST /account/delete` | see below |

Code: `routes/auth_extra.py`, `routes/account.py`, `services/auth_token_service.py`, `services/oauth_service.py`, `services/account_service.py`,
templates `auth_*.html`, `account_settings.html`. Small edits: `routes/auth.py`, `services/auth_service.py`, `utils/authz.py`,
`services/freelancer_service.py`, `services/profile_service.py`, `templates/login.html`, `freelancer_public_profile.html`.

### Tokens and codes (`auth_tokens`)
Only hashes are stored: SHA-256 of the URL token, HMAC-SHA256 (keyed with `SECRET_KEY`) of the OTP. `expires_at`, `used_at` (single use, set atomically),
`attempts` (5 wrong codes lock the row; a new code must be requested). Issuing a new token retires older unused ones of the same kind. A TTL index removes old rows.

### Gating
`register_user` is unchanged for callers. New users get `email_verified: false` only when `REQUIRE_EMAIL_VERIFICATION` is true; accounts without the
field (legacy) count as verified. Unverified users cannot log in when it is required. In development without `SMTP_HOST` the mail is written to the server log
(`utils/emailer`); in production a missing SMTP server returns failure and is never replaced by auto-verification.

### Sessions
`start_session` creates a permanent session with `iat` and `last_seen`. `login_required`/`role_required` (via `utils.authz.session_problem`) end the session when:
idle longer than `SESSION_IDLE_MINUTES` (default 60), the account is suspended/deleted, or `password_changed_at` is later than `iat`
(so a password change or reset signs out every other device). Sessions without `iat` (older ones) are only idle-checked when `last_seen` exists.

### Google OAuth (Authlib) - requires credentials
Set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `PUBLIC_BASE_URL`, and register `<PUBLIC_BASE_URL>/auth/google/callback` in Google Cloud Console.
`state` and `nonce` are generated per attempt, stored in the session and compared in constant time; Authlib validates them and the ID token again.
An existing account is linked only when Google reports `email_verified: true`; ADMIN accounts are never linked. New Google users pick CLIENT or FREELANCER on a chooser page
(ADMIN is refused) and get a random unusable password plus `google_sub`. Tests replace `oauth_service.exchange`, so no network is used. The live Google flow was NOT exercised.

### Input validation / injection review
Flask `request.args/form` values are always strings; operators can only arrive through JSON. Every JSON endpoint (chatbot, assistant, budget) and every new route
passes values through `clean_str` / `to_oid`, which turn dicts, lists and numbers into `""`/`None`. `tests/test_auth_security.py::TestInjection` posts `{"$ne": ...}`,
arrays and `field[$ne]=` query strings and asserts nothing changes. Admin log filters sanitise `action`/`actor` before building the query.

### Account deletion - exactly what happens (`account_service.delete_account`)
Requires the current password and typing DELETE; ADMIN accounts are refused.
* `users`: `status=DELETED`, `deleted_at`, name -> "Deleted user", email -> `deleted-<random>@deleted.invalid` (random, not reversible), password replaced by a random hash,
  `google_sub`/`privacy`/`login_otp_enabled` removed, `password_changed_at` set (all sessions die; the requesting session is cleared).
* `freelancers`/`clients` profile rows: bio, headline, title, skills, location, links, experience/education/certifications, rate, photo, portfolio cleared (row kept).
* Deleted: resumes, portfolios, notifications, chatbot history, skill-gap reports, auth tokens, saved items, assistant drafts, blocks the user created, and every file the user owns
  (bytes through `utils.uploads.delete_file` plus the `files` row).
* Kept (the other party's records): applications, contracts/workspaces, reviews, conversations, messages. They now show "Deleted user". Text the user wrote in messages
  remains visible to the other participant; uploaded attachments are removed. Reports about the user stay. In-progress contracts are not blocked or cancelled.
* Never touched: dataset collections (`api_jobs`, `ml_*`) and other users' data. Audit entry `account_deleted` holds counts only.
Deleted/private freelancer profiles are hidden from the public profile page and from freelancer search.

### Privacy flags
`users.privacy.show_email` (default false) and `users.privacy.public_profile` (default true). Missing fields keep the old behaviour.

### Audit events
`register`, `login`, `login_failed` (email only, never the password), `login_blocked_suspended`, `login_unverified`, `login_otp_failed`, `logout`, `email_verified`,
`verification_resent`, `password_reset_requested`, `password_reset`, `password_changed`, `login_otp_enabled/disabled`, `privacy_updated`, `data_exported`,
`account_deleted`, `google_linked`, `google_login_rejected`, `user_blocked/unblocked`, `user_reported`, and admin actions (`fraud.review`, `report_reviewed`, `user_suspended`,
`user_reactivated`, `admin_export`, `fraud.scan_projects`).

### Environment variables
`REQUIRE_EMAIL_VERIFICATION`, `SMTP_*`, `MAIL_FROM`, `OTP_TTL_MINUTES`, `GOOGLE_CLIENT_ID/SECRET`, `PUBLIC_BASE_URL`, `SESSION_HOURS`, `SESSION_IDLE_MINUTES` (new, default 60, read with a default).

## C. Admin dashboard (ADMIN only, real data only)

| Page | Endpoint |
|---|---|
| Advanced insights (charts, KPIs, evaluation, chatbot, budgets) | `admin_ai.insights` `/admin/insights` |
| Flagged jobs + review UI | `admin_ai.flagged` `/admin/flagged`, `POST /admin/flagged/<id>/review`, `POST /admin/flagged/scan` |
| Reported users | `admin_ai.reports` `/admin/reports`, `POST /admin/reports/<id>/status`, `POST /admin/users/<id>/suspend`, `.../reactivate` |
| Activity log | `admin_ai.audit` `/admin/audit` (audit_logs / user_activity, filters, pagination) |
| CSV export | `/admin/export/<users-growth|skills-demand|applications|flagged|audit>.csv` |

`services/admin_stats_service.py` computes everything from the database; empty data gives zeros/empty states. Platform budgets (INR) and dataset budgets (USD) are separate series.
Dataset skill demand is a bounded sample (1500 postings) cached for `RECOMMENDATION_CACHE_TTL` seconds. CSV cells that are text starting with `= + - @` get a leading quote.
Suspension is a manual action only (typed `SUSPEND` plus a reason, audited, not possible for ADMIN accounts or oneself); nothing bans automatically. Flag review never closes projects.
Existing `/admin/dashboard`, `/admin/analytics`, `/admin/evaluation` are unchanged except for links to the new pages.

## Limitations
* Rate limits and login throttle live in process memory (single gunicorn worker).
* Verification links use `PUBLIC_BASE_URL` or the request host; set `PUBLIC_BASE_URL` in production.
* Google-only accounts have no known password; use "Forgot password" to set one.
* CSP still allows inline scripts (chart data).
* Evaluation numbers shown are those stored in `evaluation_reports` or `reports/*.json`; nothing is computed on the fly.
