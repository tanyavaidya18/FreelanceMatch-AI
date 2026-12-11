"""
CSRF protection for FreelanceMatch (Phase 14) - no extra package needed.

How it works
  * Each browser session gets a random token (stored in the signed session cookie).
  * Every state-changing request (POST/PUT/PATCH/DELETE) must send that token back, either in the
    hidden form field `csrf_token` or in the `X-CSRF-Token` header. Templates add the field with
    {{ csrf_input() }}.
  * The comparison is constant-time. A missing or wrong token gets a 400 page.
  * GET/HEAD/OPTIONS are never changed by the app, so they are not checked.

Switch off only for tests of earlier phases by setting CSRF_ENABLED=false (see config.py).
"""

import hmac
import secrets

from flask import abort, current_app, request, session
from markupsafe import Markup, escape

FIELD_NAME = "csrf_token"
HEADER_NAME = "X-CSRF-Token"
SAFE_METHODS = ("GET", "HEAD", "OPTIONS", "TRACE")


def get_token():
    """The session's CSRF token (created on first use)."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def csrf_input():
    """Hidden <input> for forms: {{ csrf_input() }}."""
    return Markup('<input type="hidden" name="%s" value="%s">') % (FIELD_NAME, escape(get_token()))


def verify_request():
    """before_request hook: abort(400) when the token is missing or wrong."""
    if not current_app.config.get("CSRF_ENABLED", True):
        return
    if request.method in SAFE_METHODS:
        return
    expected = session.get("_csrf_token")
    supplied = request.form.get(FIELD_NAME) or request.headers.get(HEADER_NAME) or ""
    if not expected or not supplied or not hmac.compare_digest(str(expected), str(supplied)):
        abort(400, description="csrf")


def init_csrf(app):
    app.before_request(verify_request)
    app.jinja_env.globals["csrf_input"] = csrf_input
    app.jinja_env.globals["csrf_token"] = get_token
