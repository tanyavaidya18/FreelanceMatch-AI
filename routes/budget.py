"""Budget estimate page + JSON endpoints (Phase 23A) and client-only risk preview (Phase 23B)."""

import logging

from flask import Blueprint, jsonify, render_template, request, session

from services import budget_service, fraud_service
from utils.authz import login_required, role_required
from utils.common import clean_float, clean_str, clean_text, split_list
from utils.limiter import rate_limit

logger = logging.getLogger(__name__)
budget_bp = Blueprint("budget", __name__, url_prefix="/budget")


@budget_bp.app_context_processor
def _inject_risk_helper():
    """Lets project_detail.html render the owner-only risk badge without touching the project routes."""
    def project_risk(project):
        try:
            owner = session.get("user_id")
            if not project or not owner or str(project.get("client_id")) != str(owner) or session.get("role") != "CLIENT":
                return None
            return fraud_service.assess(
                project.get("title"), project.get("description"), project.get("budget"), project.get("budget_type"),
                {"ref_id": str(project.get("_id", ""))})
        except Exception:
            logger.exception("risk badge failed")
            return None
    return {"project_risk": project_risk}


def _payload():
    data = request.get_json(silent=True) or {}
    return data if isinstance(data, dict) else {}


@budget_bp.route("/")
@login_required
@role_required("CLIENT", "FREELANCER")
@rate_limit("budget_page", 60, 60)
def index():
    from config import Config
    from ml import budget_model as bm
    status = {k: bm.load_kind(k)[0] is not None for k in bm.KINDS}
    report = budget_service.latest_budget_report()
    return render_template("budget_index.html", trained=status, report=report, default_currency=Config.DEFAULT_CURRENCY,
                           role=session.get("role"))


@budget_bp.route("/api/estimate", methods=["POST"])
@login_required
@role_required("CLIENT", "FREELANCER")
@rate_limit("budget_estimate", 30, 60)
def api_estimate():
    d = _payload()
    title = clean_str(d.get("title"), 200)
    description = clean_text(d.get("description"), 6000)
    if not title and not description:
        return jsonify(ok=False, error="Enter a title or a description."), 400
    skills = split_list(d.get("skills"), 30)
    ptype = clean_str(d.get("project_type"), 10).upper()
    ptype = ptype if ptype in ("FIXED", "HOURLY") else "FIXED"
    result = budget_service.estimate(title, description, skills, ptype, clean_str(d.get("category"), 80),
                                     clean_str(d.get("country"), 80), clean_str(d.get("currency"), 3).upper() or None)
    return jsonify(ok=True, estimate=result)


@budget_bp.route("/api/risk", methods=["POST"])
@login_required
@role_required("CLIENT")
@rate_limit("risk_preview", 30, 60)
def api_risk():
    d = _payload()
    title = clean_str(d.get("title"), 200)
    description = clean_text(d.get("description"), 6000)
    if not title and not description:
        return jsonify(ok=False, error="Enter a title or a description."), 400
    budget = clean_float(d.get("budget")) if d.get("budget") not in (None, "") else None
    btype = clean_str(d.get("budget_type"), 10).upper() or None
    return jsonify(ok=True, risk=fraud_service.assess(title, description, budget, btype))
