"""Account settings (Phase 24), prefix /account: password, login OTP, privacy, block/report, export, deletion."""

import json

from flask import Blueprint, Response, flash, jsonify, redirect, render_template, request, session, url_for

from services import account_service as acc
from services import safety_service as safety
from utils.audit import audit
from utils.authz import login_required
from utils.common import clean_str, utcnow
from utils.limiter import rate_limit

account_bp = Blueprint("account", __name__, url_prefix="/account")


def _back():
    return redirect(url_for("account.settings"))


def _wants_json():
    return request.is_json or request.accept_mimetypes.best == "application/json"


@account_bp.route("/settings")
@login_required
def settings():
    user = acc.get_user(session["user_id"])
    return render_template("account_settings.html", user=user, privacy=acc.privacy_of(user),
                           blocked=acc.blocked_users(session["user_id"]), reports=acc.my_reports(session["user_id"]),
                           reasons=safety.REPORT_REASONS)


@account_bp.route("/password", methods=["POST"])
@login_required
@rate_limit("acc_password", 10, 600)
def password():
    try:
        acc.change_password(session["user_id"], request.form.get("current_password"), request.form.get("new_password"),
                            request.form.get("confirm_password"))
    except acc.AccountError as exc:
        flash(exc.message, "danger")
        return _back()
    import time
    session["iat"] = time.time()                    # this session survives; every other one is now invalid
    flash("Password changed. Other devices were signed out.", "success")
    return _back()


@account_bp.route("/login-otp", methods=["POST"])
@login_required
@rate_limit("acc_otp", 10, 600)
def login_otp():
    enable = clean_str(request.form.get("enabled"), 5) == "1"
    try:
        acc.set_login_otp(session["user_id"], enable, request.form.get("current_password"))
    except acc.AccountError as exc:
        flash(exc.message, "danger")
        return _back()
    flash("Email sign-in code turned on." if enable else "Email sign-in code turned off.", "success")
    return _back()


@account_bp.route("/privacy", methods=["POST"])
@login_required
def privacy():
    acc.set_privacy(session["user_id"], request.form.get("show_email") == "1", request.form.get("public_profile") == "1")
    flash("Privacy settings saved.", "success")
    return _back()


@account_bp.route("/block/<user_id>", methods=["POST"])
@login_required
@rate_limit("acc_block", 30, 600)
def block(user_id):
    try:
        safety.block_user(session["user_id"], user_id)
        flash("User blocked.", "success")
    except safety.SafetyError as exc:
        flash(exc.message, "danger")
    if _wants_json():
        return jsonify(ok=True)
    from urllib.parse import urlparse
    ref = request.referrer
    if ref and urlparse(ref).netloc == request.host:          # only ever bounce back to this site
        return redirect(ref)
    return _back()


@account_bp.route("/unblock/<user_id>", methods=["POST"])
@login_required
@rate_limit("acc_unblock", 30, 600)
def unblock(user_id):
    safety.unblock_user(session["user_id"], user_id)
    flash("User unblocked.", "success")
    return _back()


@account_bp.route("/report/<user_id>", methods=["POST"])
@login_required
@rate_limit("acc_report", 10, 3600)
def report(user_id):
    try:
        safety.report_user(session["user_id"], user_id, request.form.get("reason"), request.form.get("details", ""))
        flash("Thank you. An administrator will review your report.", "success")
    except safety.SafetyError as exc:
        flash(exc.message, "danger")
    return _back()


@account_bp.route("/export")
@login_required
@rate_limit("acc_export", 5, 3600)
def export():
    data = acc.export_user_data(session["user_id"])
    stamp = utcnow().strftime("%Y%m%d")
    return Response(json.dumps(data, indent=2, default=str), mimetype="application/json",
                    headers={"Content-Disposition": f"attachment; filename=freelancematch-export-{stamp}.json"})


@account_bp.route("/delete", methods=["POST"])
@login_required
@rate_limit("acc_delete", 5, 3600)
def delete():
    if clean_str(request.form.get("confirm"), 10) != "DELETE":
        flash('Type DELETE to confirm.', "danger")
        return _back()
    try:
        acc.delete_account(session["user_id"], request.form.get("password"))
    except acc.AccountError as exc:
        flash(exc.message, "danger")
        return _back()
    session.clear()
    flash("Your account was deleted and your personal data removed.", "success")
    return redirect(url_for("auth.login"))
