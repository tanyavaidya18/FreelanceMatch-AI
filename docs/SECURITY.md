# Security overview (FreelanceMatch)

* **Passwords**: Werkzeug salted hashes; 8-128 characters with a letter and a number; never logged or audited.
* **Sessions**: HttpOnly, SameSite=Lax cookies (Secure in production), permanent with lifetime `SESSION_HOURS`, idle timeout `SESSION_IDLE_MINUTES`,
  new session on every login, `iat` compared with `password_changed_at` so a password change/reset signs out other devices; suspended/deleted accounts are signed out.
* **CSRF**: token on every POST (`utils/csrf.py`); JSON uses `X-CSRF-Token`.
* **Brute force**: login throttle by address+email, rate limits on verification, reset, OTP, report, export and deletion routes; 6-digit codes lock after 5 wrong attempts.
* **Enumeration**: forgot-password, resend and code checks answer identically for known and unknown addresses.
* **Tokens**: only SHA-256 (links) / keyed HMAC (codes) are stored; single use; expiry enforced; older tokens retired when a new one is issued.
* **Email verification** is required by default in production (`REQUIRE_EMAIL_VERIFICATION`); config validation refuses production start without SMTP in that case. No auto-verification in production.
* **OAuth**: state + nonce verified; account linking only for verified Google emails; never ADMIN; disabled without credentials.
* **Injection**: request values reach MongoDB only through `clean_str`/`to_oid`/validated enums; JSON operators/arrays are rejected; covered by tests.
* **XSS**: Jinja autoescape everywhere, no `|safe`; chart data embedded as JSON; CSV exports neutralise formula cells.
* **Authorisation**: role decorators on every admin route (ADMIN only); ownership checks on user data; uploads served through an authorised route.
* **Privacy**: `privacy.show_email` / `privacy.public_profile`; JSON export of own data; account deletion anonymises (see `docs/PHASE_24_security_admin.md`).
* **Audit**: append-only `audit_logs` for sign-in, security and admin actions; no secrets in entries.
* **Headers**: CSP, X-Frame-Options, nosniff, Referrer-Policy, HSTS in production, `no-store` for signed-in pages.

## Known limitations
In-memory rate limiting (single worker); CSP allows `'unsafe-inline'` scripts; no two-factor authenticator app (email codes only); verification and reset links depend on a correct `PUBLIC_BASE_URL`;
messages written by a deleted user stay visible to the other participant; Google sign-in has only been tested with mocks.
