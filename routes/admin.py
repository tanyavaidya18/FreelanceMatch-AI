"""
Admin-only routes.

  Phase 3   /admin/dashboard      landing page (now shows real platform statistics)
  Phase 13  /admin/analytics      charts and tables computed from the live database
            /admin/evaluation     latest recommendation-model evaluation report
            /admin/evaluation/run (POST) run a new evaluation and store the report

Everything here is restricted to the ADMIN role (login_required + role_required), is read-only
for platform data, and the only thing ever written is one new row in `evaluation_reports`.
Admin accounts can only be created via utils/create_admin.py, never through registration.
"""

import logging

from flask import Blueprint, flash, redirect, render_template, session, url_for
from pymongo.errors import PyMongoError

from services import analytics_service as analytics
from services import evaluation_service as evaluation
from utils.authz import login_required, role_required

logger = logging.getLogger(__name__)

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")

# Admin pages run several aggregations; if MongoDB is down show a friendly message, not a stack trace.
DB_PROBLEM = "The database could not be reached, so no statistics can be shown right now. Please try again shortly."


@admin_bp.route("/dashboard")
@login_required
@role_required("ADMIN")
def dashboard():
    try:
        stats = analytics.get_platform_stats()
        recent = analytics.get_recent_activity()
        error = None
    except PyMongoError:
        logger.exception("Admin dashboard statistics failed")
        stats, recent, error = None, [], DB_PROBLEM
    return render_template("admin_dashboard.html", name=session.get("name"), stats=stats, recent=recent, error=error,
                           active="dashboard")


@admin_bp.route("/analytics")
@login_required
@role_required("ADMIN")
def analytics_page():
    try:
        data = analytics.get_analytics()
        charts = analytics.build_chart_payload(data)
        error = None
    except PyMongoError:
        logger.exception("Admin analytics failed")
        data, charts, error = None, {}, DB_PROBLEM
    return render_template("admin_analytics.html", data=data, charts=charts, error=error, active="analytics",
                           type_labels=analytics.TYPE_LABELS)


@admin_bp.route("/evaluation")
@login_required
@role_required("ADMIN")
def evaluation_page():
    try:
        report = evaluation.latest_report()
        error = None
    except PyMongoError:
        logger.exception("Could not read the evaluation report")
        report, error = None, DB_PROBLEM
    return render_template("admin_evaluation.html", report=report, error=error, active="evaluation",
                           charts=evaluation.build_chart_payload(report), min_queries=evaluation.MIN_QUERIES)


@admin_bp.route("/evaluation/run", methods=["POST"])
@login_required
@role_required("ADMIN")
def run_evaluation():
    """Run the evaluation (a few seconds to a minute) and store the result as a new report."""
    try:
        report = evaluation.run_evaluation()
        evaluation.save_report(report)
    except Exception:                                   # never show a traceback; the cause is in the server log
        logger.exception("Evaluation run failed")
        flash("The evaluation could not be completed. Check the server log for details.", "danger")
    else:
        flash("Evaluation finished and the new report was saved.", "success")
    return redirect(url_for("admin.evaluation_page"))
