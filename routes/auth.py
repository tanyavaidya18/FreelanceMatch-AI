"""
Authentication routes: register, login, logout.
"""

from flask import Blueprint, current_app, render_template, request, redirect, url_for, session, flash

from services.auth_service import (register_user, authenticate_user, EmailAlreadyExistsError, start_session,
                                   verification_required, is_email_verified)
from utils.audit import audit
from utils.security import validate_registration_input, normalize_email
from utils import rate_limit

auth_bp = Blueprint("auth", __name__)

ROLE_DASHBOARD_ENDPOINT = {
    "CLIENT": "client.dashboard",
    "FREELANCER": "freelancer.dashboard",
    "ADMIN": "admin.dashboard",
}


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    name = request.form.get("name", "")
    email = request.form.get("email", "")
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")
    role = request.form.get("role", "")

    errors = validate_registration_input(name, email, password, confirm_password, role)

    if not errors:
        try:
            new_id = register_user(name=name, email=email, password=password, role=role)
            audit("register", actor_id=new_id, actor_role=role, target_type="user", target_id=new_id)
            if verification_required():                       # Phase 24: confirm the address before the first sign-in
                from routes.auth_extra import send_verification_email
                try:
                    send_verification_email(new_id)
                except Exception:                                 # the account exists; the user can request a new code
                    current_app.logger.exception("Verification email could not be sent")
                session["pending_verify_email"] = normalize_email(email)
                flash("Account created. We sent a verification link and a 6-digit code to your email.", "success")
                return redirect(url_for("auth_extra.verify"))
        except EmailAlreadyExistsError:
            errors.append("An account with this email already exists.")
        except Exception:
            errors.append(
                "Something went wrong while creating your account. "
                "Please make sure the database is running and try again."
            )

    if errors:
        for message in errors:
            flash(message, "danger")
        return render_template("register.html", form_name=name, form_email=email, form_role=role)

    flash("Account created successfully. Please log in.", "success")
    return redirect(url_for("auth.login"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "")
    password = request.form.get("password", "")

    # Phase 14: slow down password guessing (failed attempts per client address + email).
    max_failures = current_app.config["LOGIN_MAX_FAILURES"]
    window = current_app.config["LOGIN_WINDOW_MINUTES"]
    blocked, wait = rate_limit.is_blocked(request.remote_addr, email, max_failures, window)
    if blocked:
        flash(f"Too many failed sign-in attempts. Please try again in {max(1, wait // 60 + 1)} minute(s).", "danger")
        return render_template("login.html", form_email=email), 429

    try:
        user = authenticate_user(email, password)
    except Exception:
        flash(
            "Something went wrong while signing you in. "
            "Please make sure the database is running and try again.",
            "danger",
        )
        return render_template("login.html", form_email=email)

    if user is None or user.get("status") == "DELETED":
        rate_limit.record_failure(request.remote_addr, email)
        audit("login_failed", actor_id=None, target_type="user", meta={"email": normalize_email(email)[:120]})
        flash("Invalid email or password.", "danger")
        return render_template("login.html", form_email=email)

    if user.get("status") == "SUSPENDED":                 # correct password, but an administrator suspended the account
        audit("login_blocked_suspended", actor_id=user["_id"], actor_role=user.get("role"), target_type="user", target_id=user["_id"])
        flash("This account has been suspended. Please contact support.", "danger")
        return render_template("login.html", form_email=email), 403

    rate_limit.clear(request.remote_addr, email)
    if verification_required() and not is_email_verified(user):
        session.clear()
        session["pending_verify_email"] = normalize_email(email)
        audit("login_unverified", actor_id=user["_id"], actor_role=user.get("role"), target_type="user", target_id=user["_id"])
        flash("Please verify your email address first. Enter the 6-digit code we sent you, or request a new one.", "warning")
        return redirect(url_for("auth_extra.verify"))

    if user.get("login_otp_enabled"):                      # second step: emailed one-time code
        from routes.auth_extra import begin_login_otp
        return begin_login_otp(user)

    start_session(user)                  # Phase 14/24: new session on login (prevents fixation), stamped with `iat`
    audit("login", actor_id=user["_id"], actor_role=user["role"], target_type="user", target_id=user["_id"],
          meta={"method": "password"})

    destination = ROLE_DASHBOARD_ENDPOINT.get(user["role"], "home")
    return redirect(url_for(destination))


@auth_bp.route("/logout")
def logout():
    if session.get("user_id"):
        audit("logout")
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.login"))
