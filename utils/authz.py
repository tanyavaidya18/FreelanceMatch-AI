"""
Reusable route-protection decorators for FreelanceMatch.
"""

from functools import wraps
import time

from flask import session, redirect, url_for, flash, abort, current_app


def session_problem():
    """Phase 24 session security. None when the session is fine, else a short reason (the session is cleared).
    Sessions created by services.auth_service.start_session carry `iat` and `last_seen`; older/test sessions without
    them are only subject to the account-status check below when they have `iat`."""
    if "user_id" not in session:
        return None
    now = time.time()
    idle = float(current_app.config.get("SESSION_IDLE_MINUTES", 60)) * 60
    last = session.get("last_seen")
    if last is not None and now - float(last) > idle:
        session.clear()
        return "Your session expired because you were inactive. Please log in again."
    iat = session.get("iat")
    if iat is not None:
        try:
            from utils.common import aware, to_oid
            from utils.db import get_db
            user = get_db().users.find_one({"_id": to_oid(session["user_id"])}, {"password_changed_at": 1, "status": 1})
        except Exception:
            user = False                                    # database hiccup: do not lock everyone out
        if user is None or (user and user.get("status") in ("DELETED", "SUSPENDED")):
            session.clear()
            return "Please log in again."
        changed = user.get("password_changed_at") if user else None
        if changed is not None and float(iat) < aware(changed).timestamp():
            session.clear()
            return "Your password was changed, so you were signed out. Please log in again."
    if last is None or now - float(last) > 60:
        session["last_seen"] = now
    return None


def current_user():
    if "user_id" not in session:
        return None
    return {
        "user_id": session.get("user_id"),
        "name": session.get("name"),
        "role": session.get("role"),
    }


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("auth.login"))
        problem = session_problem()
        if problem:
            flash(problem, "warning")
            return redirect(url_for("auth.login"))
        return view_func(*args, **kwargs)
    return wrapped


def role_required(*allowed_roles):
    def decorator(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            user = current_user()
            if user is None:
                flash("Please log in to continue.", "warning")
                return redirect(url_for("auth.login"))
            problem = session_problem()
            if problem:
                flash(problem, "warning")
                return redirect(url_for("auth.login"))
            if user["role"] not in allowed_roles:
                abort(403)
            return view_func(*args, **kwargs)
        return wrapped
    return decorator
