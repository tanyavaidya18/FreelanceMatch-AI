"""
Extra authentication (Phase 24), prefix /auth: email verification (link + 6-digit code), resend, forgot/reset password,
optional login OTP (second step), Google OAuth. Responses never reveal whether an email address has an account.
"""

import hmac
import time

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for

from services import auth_token_service as tokens
from services import oauth_service
from services.auth_service import (find_user_by_email, is_email_verified, register_user, set_password, start_session)
from utils import limiter
from utils.audit import audit
from utils.common import clean_str, to_oid
from utils.db import get_db
from utils.emailer import send_email
from utils.limiter import rate_limit
from utils.security import is_strong_password, normalize_email

auth_extra_bp = Blueprint("auth_extra", __name__, url_prefix="/auth")

RESET_TTL_MINUTES = 30
GENERIC_CODE_ERROR = "That code is invalid or has expired. Request a new one."
DASHBOARDS = {"CLIENT": "client.dashboard", "FREELANCER": "freelancer.dashboard", "ADMIN": "admin.dashboard"}


def _base_url():
    base = current_app.config.get("PUBLIC_BASE_URL") or request.url_root
    return base.rstrip("/")


def _usable(user):
    return bool(user) and user.get("status") not in ("DELETED", "SUSPENDED")


# ------------------------------------------------------------------------------------------------ verification
def send_verification_email(user_id):
    user = get_db().users.find_one({"_id": to_oid(user_id) if isinstance(user_id, str) else user_id})
    if not user:
        return False
    ttl = tokens.otp_ttl_minutes()
    raw, otp = tokens.issue(user["_id"], "verify_email", ttl, with_otp=True)
    link = f"{_base_url()}{url_for('auth_extra.verify_link', token=raw)}"
    body = (f"Hi {user.get('name', '')},\n\nConfirm your FreelanceMatch email address.\n\n"
            f"Your code: {otp}  (valid for {ttl} minutes)\nOr open this link: {link}\n\n"
            "If you did not create an account you can ignore this email.")
    return send_email(user["email"], "Verify your FreelanceMatch email", body)


def _mark_verified(user_id):
    get_db().users.update_one({"_id": user_id}, {"$set": {"email_verified": True}})
    audit("email_verified", actor_id=user_id, target_type="user", target_id=user_id)


@auth_extra_bp.route("/verify", methods=["GET", "POST"])
@rate_limit("verify_code", 20, 600)
def verify():
    email = normalize_email(request.form.get("email") or session.get("pending_verify_email") or "")
    if request.method == "GET":
        return render_template("auth_verify.html", email=email)
    code = clean_str(request.form.get("code"), 12)
    user = find_user_by_email(email) if clean_str(email, 254) else None
    result = tokens.verify_otp(user["_id"], "verify_email", code) if user and _usable(user) else "invalid"
    if result == "ok":
        _mark_verified(user["_id"])
        session.pop("pending_verify_email", None)
        flash("Email verified. You can log in now.", "success")
        return redirect(url_for("auth.login"))
    flash(GENERIC_CODE_ERROR, "danger")
    return render_template("auth_verify.html", email=email), 400


@auth_extra_bp.route("/verify/<token>", methods=["GET", "POST"])
@rate_limit("verify_link", 30, 600)
def verify_link(token):
    token = clean_str(token, 100)
    if request.method == "GET":                      # a mail scanner opening the link must not consume it: confirm by POST
        return render_template("auth_verify_link.html", token=token, valid=tokens.peek_token(token, "verify_email") is not None)
    uid = tokens.consume_token(token, "verify_email")
    if uid is None:
        flash("This verification link is invalid or has expired.", "danger")
        return render_template("auth_verify_link.html", token="", valid=False), 400
    _mark_verified(uid)
    flash("Email verified. You can log in now.", "success")
    return redirect(url_for("auth.login"))


@auth_extra_bp.route("/verify/resend", methods=["POST"])
@rate_limit("verify_resend_ip", 5, 3600)
def resend_verification():
    email = normalize_email(request.form.get("email") or session.get("pending_verify_email") or "")
    user = find_user_by_email(email) if email and len(email) < 255 else None
    if _usable(user) and not is_email_verified(user) and limiter.allow(f"resend|{email}", 3, 3600):
        try:
            send_verification_email(user["_id"])
            audit("verification_resent", actor_id=user["_id"], target_type="user", target_id=user["_id"])
        except Exception:
            current_app.logger.exception("verification resend failed")
    flash("If that account exists and still needs verification, we sent a new code and link.", "info")
    return redirect(url_for("auth_extra.verify"))


# ------------------------------------------------------------------------------------------------ password reset
@auth_extra_bp.route("/forgot", methods=["GET", "POST"])
@rate_limit("forgot_ip", 8, 3600)
def forgot():
    if request.method == "GET":
        return render_template("auth_forgot.html", sent=False)
    email = normalize_email(request.form.get("email") or "")
    user = find_user_by_email(email) if email and len(email) < 255 else None
    if _usable(user) and limiter.allow(f"forgot|{email}", 3, 3600):
        try:
            raw, _ = tokens.issue(user["_id"], "reset_password", RESET_TTL_MINUTES)
            link = f"{_base_url()}{url_for('auth_extra.reset', token=raw)}"
            send_email(user["email"], "Reset your FreelanceMatch password",
                       f"Open this link to choose a new password (valid {RESET_TTL_MINUTES} minutes):\n{link}\n\n"
                       "If you did not ask for this, ignore this email.")
            audit("password_reset_requested", actor_id=user["_id"], target_type="user", target_id=user["_id"])
        except Exception:
            current_app.logger.exception("reset email failed")
    return render_template("auth_forgot.html", sent=True)


@auth_extra_bp.route("/reset/<token>", methods=["GET", "POST"])
@rate_limit("reset", 20, 600)
def reset(token):
    token = clean_str(token, 100)
    if tokens.peek_token(token, "reset_password") is None:
        return render_template("auth_reset.html", token="", valid=False), 400
    if request.method == "GET":
        return render_template("auth_reset.html", token=token, valid=True)
    password, confirm = request.form.get("password"), request.form.get("confirm_password")
    if not isinstance(password, str) or password != confirm:
        flash("Passwords do not match.", "danger")
        return render_template("auth_reset.html", token=token, valid=True), 400
    ok, message = is_strong_password(password)
    if not ok:
        flash(message, "danger")
        return render_template("auth_reset.html", token=token, valid=True), 400
    uid = tokens.consume_token(token, "reset_password")
    if uid is None:
        return render_template("auth_reset.html", token="", valid=False), 400
    set_password(uid, password)
    tokens.invalidate(uid)
    audit("password_reset", actor_id=uid, target_type="user", target_id=uid)
    session.clear()
    flash("Password updated. Please log in with your new password.", "success")
    return redirect(url_for("auth.login"))


# ------------------------------------------------------------------------------------------------ login OTP
def begin_login_otp(user):
    """Password was right and the user enabled the second step: mail a code, park a pending marker (not a login)."""
    session.clear()
    ttl = tokens.otp_ttl_minutes()
    _, otp = tokens.issue(user["_id"], "login_otp", ttl, with_otp=True, with_link=False)
    send_email(user["email"], "Your FreelanceMatch sign-in code",
               f"Your sign-in code is {otp}. It is valid for {ttl} minutes. If this was not you, change your password.")
    session["otp_pending"] = {"user_id": str(user["_id"]), "at": time.time()}
    return redirect(url_for("auth_extra.login_otp"))


@auth_extra_bp.route("/login-otp", methods=["GET", "POST"])
@rate_limit("login_otp", 15, 600)
def login_otp():
    pending = session.get("otp_pending")
    if not pending or time.time() - pending.get("at", 0) > tokens.otp_ttl_minutes() * 60:
        session.pop("otp_pending", None)
        flash("Your sign-in session expired. Please log in again.", "warning")
        return redirect(url_for("auth.login"))
    if request.method == "GET":
        return render_template("auth_login_otp.html")
    uid = to_oid(pending["user_id"])
    result = tokens.verify_otp(uid, "login_otp", clean_str(request.form.get("code"), 12))
    user = get_db().users.find_one({"_id": uid})
    if result == "ok" and _usable(user):
        start_session(user)
        audit("login", actor_id=user["_id"], actor_role=user["role"], target_type="user", target_id=user["_id"],
              meta={"method": "password+otp"})
        return redirect(url_for(DASHBOARDS.get(user["role"], "home")))
    audit("login_otp_failed", actor_id=uid, target_type="user", target_id=uid, meta={"result": result})
    if result == "locked":
        session.pop("otp_pending", None)
        flash("Too many wrong codes. Please log in again to get a new one.", "danger")
        return redirect(url_for("auth.login"))
    flash(GENERIC_CODE_ERROR, "danger")
    return render_template("auth_login_otp.html"), 400


# ------------------------------------------------------------------------------------------------ Google OAuth
@auth_extra_bp.route("/google")
@rate_limit("google_start", 20, 600)
def google():
    if not oauth_service.enabled():
        abort(404)
    state, nonce = oauth_service.new_state_and_nonce()
    session["oauth_state"], session["oauth_nonce"] = state, nonce
    return oauth_service.authorize_redirect(f"{_base_url()}{url_for('auth_extra.google_callback')}", state, nonce)


def _finish_google_login(user, method="google"):
    start_session(user)
    audit("login", actor_id=user["_id"], actor_role=user["role"], target_type="user", target_id=user["_id"],
          meta={"method": method})
    return redirect(url_for(DASHBOARDS.get(user["role"], "home")))


@auth_extra_bp.route("/google/callback")
@rate_limit("google_cb", 20, 600)
def google_callback():
    if not oauth_service.enabled():
        abort(404)
    expected, nonce = session.pop("oauth_state", None), session.pop("oauth_nonce", None)
    supplied = request.args.get("state", "")
    if (not expected or not isinstance(supplied, str) or not hmac.compare_digest(str(expected), supplied)
            or request.args.get("error")):
        audit("google_login_rejected", meta={"reason": "state_or_error"})
        flash("Google sign-in could not be completed. Please try again.", "danger")
        return redirect(url_for("auth.login"))
    try:
        claims = oauth_service.exchange(nonce)
    except Exception:
        current_app.logger.exception("Google token exchange failed")
        flash("Google sign-in failed. Please try again.", "danger")
        return redirect(url_for("auth.login"))
    sub, email = clean_str(claims.get("sub"), 100), normalize_email(clean_str(claims.get("email"), 254))
    verified = oauth_service.truthy_verified(claims.get("email_verified"))
    if not sub or not email or not verified:
        audit("google_login_rejected", meta={"reason": "unverified_email"})
        flash("Your Google email address is not verified, so it cannot be used to sign in.", "danger")
        return redirect(url_for("auth.login"))
    db = get_db()
    user = db.users.find_one({"google_sub": sub})
    if user is None:
        user = find_user_by_email(email)
        if user is not None:
            if user.get("role") == "ADMIN" or not _usable(user):
                flash("This account cannot sign in with Google.", "danger")
                return redirect(url_for("auth.login"))
            db.users.update_one({"_id": user["_id"]}, {"$set": {"google_sub": sub, "email_verified": True}})
            audit("google_linked", actor_id=user["_id"], target_type="user", target_id=user["_id"])
    if user is not None:
        if not _usable(user):
            flash("This account cannot sign in.", "danger")
            return redirect(url_for("auth.login"))
        return _finish_google_login(user)
    session["oauth_pending"] = {"sub": sub, "email": email, "name": clean_str(claims.get("name"), 100) or email.split("@")[0]}
    return redirect(url_for("auth_extra.google_choose"))


@auth_extra_bp.route("/google/choose", methods=["GET", "POST"])
def google_choose():
    pending = session.get("oauth_pending")
    if not pending:
        return redirect(url_for("auth.login"))
    if request.method == "GET":
        return render_template("auth_google_choose.html", email=pending["email"])
    role = clean_str(request.form.get("role"), 20)
    if role not in ("CLIENT", "FREELANCER"):                  # never ADMIN
        flash("Please choose Client or Freelancer.", "danger")
        return render_template("auth_google_choose.html", email=pending["email"]), 400
    import secrets as _s
    from services.auth_service import EmailAlreadyExistsError
    try:
        uid = register_user(pending["name"], pending["email"], _s.token_urlsafe(32), role, email_verified=True,
                            google_sub=pending["sub"])
    except EmailAlreadyExistsError:
        session.pop("oauth_pending", None)
        flash("An account with this email already exists.", "danger")
        return redirect(url_for("auth.login"))
    session.pop("oauth_pending", None)
    audit("register", actor_id=uid, actor_role=role, target_type="user", target_id=uid, meta={"method": "google"})
    return _finish_google_login(get_db().users.find_one({"_id": to_oid(uid)}))
