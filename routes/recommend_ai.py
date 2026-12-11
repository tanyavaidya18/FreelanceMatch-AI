"""
AI recommendation pages (Phase 16): semantic + hybrid matching with a per-item explanation.

  GET  /ai-recommendations/                          freelancer: own recommendations (?source=projects|jobs&mode=tfidf|semantic|hybrid&page=)
                                                     client: pick one of their own projects
  GET  /ai-recommendations/project/<project_id>      client (owner) or admin: freelancers for one project
  GET  /ai-recommendations/api/freelancer            JSON for the logged-in freelancer
  GET  /ai-recommendations/api/project/<project_id>  JSON for the project owner
  POST /ai-recommendations/api/save                  save / unsave an item (feeds the personalisation boost)

The freelancer is ALWAYS the session user (no user id in any URL). Project pages follow routes/client.project_recommendations:
404 = unknown/invalid id, 403 = someone else's project. All JSON endpoints are rate-limited; POST needs the CSRF token.
"""

import logging

from flask import Blueprint, abort, jsonify, render_template, request, session, url_for

from services import hybrid_service as hs
from utils.authz import login_required, role_required
from utils.common import clean_str, to_oid, utcnow
from utils.db import get_db
from utils.limiter import rate_limit
from utils.pagination import paginate, parse_page_arg

logger = logging.getLogger(__name__)
recommend_bp = Blueprint("recommend", __name__, url_prefix="/ai-recommendations")

PER_PAGE = 10
FETCH_K = 50


def _mode(args):
    mode = clean_str(args.get("mode"), 12)
    return mode if mode in hs.MODES else "hybrid"


def _source(args):
    return "jobs" if clean_str(args.get("source"), 10) == "jobs" else "projects"


def _with_explanations(items):
    return [{"rec": r, "ex": hs.explain(r)} for r in items]


def _own_project_or_abort(project_id):
    oid = to_oid(project_id)
    project = get_db().projects.find_one({"_id": oid}) if oid else None
    if project is None:
        abort(404)
    if session.get("role") != "ADMIN" and str(project.get("client_id")) != session.get("user_id"):
        abort(403)
    return project


def _public(result):
    """JSON-safe copy: no internals beyond what the page shows."""
    out = {k: v for k, v in result.items() if k != "recommendations"}
    out["recommendations"] = [{**r, "explanation": hs.explain(r)} for r in result["recommendations"]]
    return out


@recommend_bp.route("/")
@login_required
@role_required("FREELANCER", "CLIENT")
@rate_limit("ai_recs", 60, 60)
def index():
    if session.get("role") == "CLIENT":
        from bson import ObjectId
        projects = list(get_db().projects.find({"client_id": ObjectId(session["user_id"])}, {"title": 1, "status": 1})
                        .sort("created_at", -1).limit(100))
        return render_template("ai_recs_client.html", projects=projects, project=None, result=None, items=[],
                               pagination=None, mode="hybrid", status=hs.status())
    source, mode = _source(request.args), _mode(request.args)
    result = hs.recommend_projects_for_freelancer(session["user_id"], k=FETCH_K, mode=mode, source=source)
    recs = result["recommendations"]
    pagination = paginate(len(recs), parse_page_arg(request.args), PER_PAGE)
    start = (pagination["page"] - 1) * PER_PAGE
    saved = {(d.get("project_id") or d.get("job_id")) for d in get_db().saved_projects.find(
        {"user_id": to_oid(session["user_id"])}, {"project_id": 1, "job_id": 1})}
    return render_template("ai_recs_freelancer.html", result=result, items=_with_explanations(recs[start:start + PER_PAGE]),
                           pagination=pagination, source=source, mode=mode, status=hs.status(),
                           saved_ids=[str(s) for s in saved if s is not None], modes=hs.MODES)


@recommend_bp.route("/project/<project_id>")
@login_required
@role_required("CLIENT", "ADMIN")
@rate_limit("ai_recs", 60, 60)
def project(project_id):
    project = _own_project_or_abort(project_id)
    mode = _mode(request.args)
    result = hs.recommend_freelancers_for_project(project["_id"], k=FETCH_K, mode=mode)
    recs = result["recommendations"]
    pagination = paginate(len(recs), parse_page_arg(request.args), PER_PAGE)
    start = (pagination["page"] - 1) * PER_PAGE
    return render_template("ai_recs_client.html", project=project, projects=[], result=result,
                           items=_with_explanations(recs[start:start + PER_PAGE]), pagination=pagination,
                           mode=mode, status=hs.status(), modes=hs.MODES)


@recommend_bp.route("/api/freelancer")
@login_required
@role_required("FREELANCER")
@rate_limit("ai_recs_api", 30, 60)
def api_freelancer():
    try:
        k = max(1, min(int(request.args.get("k", 10)), 50))
    except ValueError:
        k = 10
    result = hs.recommend_projects_for_freelancer(session["user_id"], k=k, mode=_mode(request.args), source=_source(request.args))
    return jsonify(ok=True, **_public(result))


@recommend_bp.route("/api/project/<project_id>")
@login_required
@role_required("CLIENT", "ADMIN")
@rate_limit("ai_recs_api", 30, 60)
def api_project(project_id):
    project = _own_project_or_abort(project_id)
    try:
        k = max(1, min(int(request.args.get("k", 10)), 50))
    except ValueError:
        k = 10
    return jsonify(ok=True, **_public(hs.recommend_freelancers_for_project(project["_id"], k=k, mode=_mode(request.args))))


@recommend_bp.route("/api/save", methods=["POST"])
@login_required
@role_required("FREELANCER")
@rate_limit("ai_recs_save", 30, 60)
def api_save():
    """Toggle a saved project / dataset job. Saved items slightly boost similar recommendations."""
    data = request.get_json(silent=True) or {}
    kind = "job_id" if clean_str(data.get("kind"), 10) == "job" else "project_id"
    item = to_oid(clean_str(data.get("id"), 40))
    if item is None:
        return jsonify(ok=False, error="Invalid id."), 400
    db = get_db()
    if kind == "project_id" and db.projects.find_one({"_id": item}, {"_id": 1}) is None:
        return jsonify(ok=False, error="Project not found."), 404
    if kind == "job_id" and db.api_jobs.find_one({"_id": item}, {"_id": 1}) is None:     # read-only lookup
        return jsonify(ok=False, error="Job not found."), 404
    flt = {"user_id": to_oid(session["user_id"]), kind: item}
    if db.saved_projects.find_one(flt):
        db.saved_projects.delete_one(flt)
        saved = False
    else:
        db.saved_projects.insert_one({**flt, "created_at": utcnow()})
        saved = True
    hs.clear_cache()
    return jsonify(ok=True, saved=saved)
