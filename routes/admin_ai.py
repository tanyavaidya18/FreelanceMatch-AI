"""Admin moderation and advanced dashboard (Phase 24C), prefix /admin. ADMIN role only; every state change is POST + CSRF + audited."""

import logging

from flask import Blueprint, Response, abort, flash, redirect, render_template, request, session, url_for
from pymongo.errors import PyMongoError

from services import account_service as acc
from services import admin_stats_service as stats
from services import fraud_service
from utils.audit import audit as audit_event
from utils.authz import login_required, role_required
from utils.common import clean_str, to_oid
from utils.db import get_db
from utils.limiter import rate_limit
from utils.pagination import paginate, parse_page_arg

logger = logging.getLogger(__name__)
admin_ai_bp = Blueprint("admin_ai", __name__, url_prefix="/admin")
PER_PAGE = 20
EXPORTS = ("users-growth", "skills-demand", "applications", "flagged", "audit")


def _admin(view):
    return login_required(role_required("ADMIN")(view))


@admin_ai_bp.route("/insights")
@_admin
def insights():
    try:
        data = {"overview": stats.overview(), "apps": stats.application_stats(), "completion": stats.completion_stats(),
                "recs": stats.recommendation_stats(), "skills": stats.skills_demand(), "budget": stats.budget_trends(),
                "chat": stats.chatbot_stats(), "evaluation": stats.evaluation_summary()}
        charts, error = stats.chart_payload(), None
    except PyMongoError:
        logger.exception("insights failed")
        data, charts, error = None, {}, "The database could not be reached. Please try again shortly."
    return render_template("admin_insights.html", d=data, charts=charts, error=error, active="insights", exports=EXPORTS)


# ------------------------------------------------------------------------------------------------ flagged jobs
@admin_ai_bp.route("/flagged")
@_admin
def flagged():
    status = clean_str(request.args.get("status"), 30)
    source = clean_str(request.args.get("source"), 20)
    page = parse_page_arg(request.args)
    items, total = fraud_service.list_flags(status or None, source or None, page, PER_PAGE)
    return render_template("admin_flagged.html", items=items, counts=fraud_service.flag_counts(), status=status, source=source,
                           pagination=paginate(total, page, PER_PAGE), active="flagged",
                           query_args={"status": status, "source": source})


@admin_ai_bp.route("/flagged/<flag_id>/review", methods=["POST"])
@_admin
@rate_limit("admin_flag_review", 120, 600)
def review_flag(flag_id):
    decision = clean_str(request.form.get("decision"), 30)
    if decision not in fraud_service.DECISIONS or to_oid(flag_id) is None:
        abort(400)
    if fraud_service.review_flag(flag_id, session["user_id"], decision, request.form.get("note", "")):
        flash("Decision saved. No project was changed and no user was banned.", "success")
    else:
        flash("That flag no longer exists.", "warning")
    return redirect(request.referrer if _same_site(request.referrer) else url_for("admin_ai.flagged"))


@admin_ai_bp.route("/flagged/scan", methods=["POST"])
@_admin
@rate_limit("admin_flag_scan", 5, 600)
def scan_flags():
    result = fraud_service.scan_projects(500)
    audit_event("fraud.scan_projects", meta={"flagged": result.get("flagged") if isinstance(result, dict) else None})
    flash("Platform projects were screened. Flags only queue items for review.", "success")
    return redirect(url_for("admin_ai.flagged"))


def _same_site(url):
    from urllib.parse import urlparse
    return bool(url) and urlparse(url).netloc == request.host


# ------------------------------------------------------------------------------------------------ reported users
@admin_ai_bp.route("/reports")
@_admin
def reports():
    status = clean_str(request.args.get("status"), 20)
    q = {"status": status} if status in ("OPEN", "REVIEWED", "DISMISSED", "ACTION_TAKEN") else {}
    page = parse_page_arg(request.args)
    db = get_db()
    total = db.user_reports.count_documents(q)
    pg = paginate(total, page, PER_PAGE)
    rows = list(db.user_reports.find(q).sort("created_at", -1).skip((pg["page"] - 1) * PER_PAGE).limit(PER_PAGE))
    ids = {r["reporter_id"] for r in rows} | {r["reported_id"] for r in rows}
    users = {u["_id"]: u for u in db.users.find({"_id": {"$in": list(ids)}}, {"name": 1, "role": 1, "status": 1})}
    for r in rows:
        r["reporter"], r["reported"] = users.get(r["reporter_id"]), users.get(r["reported_id"])
        r["report_count"] = db.user_reports.count_documents({"reported_id": r["reported_id"]})
    return render_template("admin_reports.html", rows=rows, status=status, pagination=pg, active="reports",
                           query_args={"status": status}, counts=stats._group(db.user_reports, "status"))


@admin_ai_bp.route("/reports/<report_id>/status", methods=["POST"])
@_admin
def report_status(report_id):
    try:
        acc.set_report_status(session["user_id"], report_id, request.form.get("status"), request.form.get("note", ""))
        flash("Report updated.", "success")
    except acc.AccountError as exc:
        flash(exc.message, "danger")
    return redirect(url_for("admin_ai.reports"))


@admin_ai_bp.route("/users/<user_id>/suspend", methods=["POST"])
@_admin
def suspend(user_id):
    if request.form.get("confirm") != "SUSPEND":              # explicit, typed confirmation: never a one-click or automatic action
        flash("Type SUSPEND to confirm.", "danger")
        return redirect(url_for("admin_ai.reports"))
    try:
        acc.suspend_user(session["user_id"], user_id, request.form.get("reason", ""))
        flash("User suspended. They are signed out and cannot log in until reactivated.", "success")
    except acc.AccountError as exc:
        flash(exc.message, "danger")
    return redirect(url_for("admin_ai.reports"))


@admin_ai_bp.route("/users/<user_id>/reactivate", methods=["POST"])
@_admin
def reactivate(user_id):
    try:
        acc.reactivate_user(session["user_id"], user_id)
        flash("User reactivated.", "success")
    except acc.AccountError as exc:
        flash(exc.message, "danger")
    return redirect(url_for("admin_ai.reports"))


# ------------------------------------------------------------------------------------------------ audit & exports
@admin_ai_bp.route("/audit")
@_admin
def audit():
    source = "activity" if request.args.get("source") == "activity" else "audit"
    action, actor = clean_str(request.args.get("action"), 60), clean_str(request.args.get("actor"), 24)
    page = parse_page_arg(request.args)
    rows, total = stats.activity_logs(source, action, actor, page, 25)
    return render_template("admin_audit.html", rows=rows, source=source, action=action, actor=actor,
                           pagination=paginate(total, page, 25), active="audit",
                           query_args={"source": source, "action": action, "actor": actor})


@admin_ai_bp.route("/export/<kind>.csv")
@_admin
@rate_limit("admin_export", 20, 600)
def export_csv(kind):
    if kind not in EXPORTS:
        abort(404)
    header, rows = stats.export_rows(kind)
    audit_event("admin_export", target_type="export", target_id=kind)
    return Response(stats.to_csv(header, rows), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={kind}.csv"})
