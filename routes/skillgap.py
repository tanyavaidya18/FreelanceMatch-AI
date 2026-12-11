"""Skill gap dashboard routes (Phase 18). FREELANCER only; reports are private to their owner."""

import logging

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, session, url_for

from services import skillgap_service as sg
from utils.audit import audit
from utils.authz import login_required, role_required
from utils.common import clean_str, clean_text, to_oid
from utils.limiter import rate_limit

logger = logging.getLogger(__name__)
skillgap_bp = Blueprint("skillgap", __name__, url_prefix="/skills")


def _params(source):
    kind = clean_str(source.get("target"), 10)
    if kind not in ("project", "job", "manual"):
        kind = None
    ref = clean_str(source.get("ref"), 40)
    manual = clean_text(source.get("manual"), 1500)
    interest = clean_str(source.get("interest"), 60)
    if interest not in sg.CAREER_PATHS:
        interest = None
    return kind, ref, manual, interest


def _open_projects():
    from utils.db import get_db
    return list(get_db().projects.find({"status": "OPEN"}, {"title": 1}).sort("created_at", -1).limit(50))


@skillgap_bp.route("/")
@login_required
@role_required("FREELANCER")
@rate_limit("skillgap", 60, 60)
def index():
    kind, ref, manual, interest = _params(request.args)
    analysis = sg.build_analysis(session["user_id"], kind, ref, manual, interest)
    if analysis["target"].get("error"):
        flash(analysis["target"]["error"], "warning")
    return render_template("skillgap_dashboard.html", a=analysis, kind=kind, ref=ref, manual=manual,
                           interest=interest, interests=sg.career_interests(), projects=_open_projects())


@skillgap_bp.route("/save", methods=["POST"])
@login_required
@role_required("FREELANCER")
@rate_limit("skillgap_save", 20, 60)
def save():
    kind, ref, manual, interest = _params(request.form)
    analysis = sg.build_analysis(session["user_id"], kind, ref, manual, interest)      # recomputed: client numbers never trusted
    if not analysis["gap"] and not analysis["roadmap"]:
        flash("Choose a target or a career interest first; there is nothing to save.", "warning")
        return redirect(url_for("skillgap.index"))
    report_id = sg.save_report(session["user_id"], analysis)
    audit("skillgap.save", target_type="skill_gap_report", target_id=report_id)
    flash("Report saved.", "success")
    return redirect(url_for("skillgap.report", report_id=str(report_id)))


@skillgap_bp.route("/reports")
@login_required
@role_required("FREELANCER")
def reports():
    return render_template("skillgap_reports.html", reports=sg.list_reports(session["user_id"]))


@skillgap_bp.route("/reports/<report_id>")
@login_required
@role_required("FREELANCER")
def report(report_id):
    doc = sg.get_report(session["user_id"], report_id)
    if doc is None:
        abort(404)
    return render_template("skillgap_report.html", r=doc)


@skillgap_bp.route("/reports/<report_id>/delete", methods=["POST"])
@login_required
@role_required("FREELANCER")
def delete_report(report_id):
    if sg.delete_report(session["user_id"], report_id):
        flash("Report deleted.", "success")
    else:
        abort(404)
    return redirect(url_for("skillgap.reports"))


@skillgap_bp.route("/api/demand")
@login_required
@role_required("FREELANCER")
@rate_limit("skillgap_demand", 30, 60)
def api_demand():
    return jsonify(ok=True, demand=sg.demand_stats())
