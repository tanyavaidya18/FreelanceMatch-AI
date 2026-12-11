"""AI writing assistant routes (Phase 19). Nothing here submits an application; drafts only pre-fill forms."""

import logging

from flask import Blueprint, jsonify, render_template, request, session

from services import assistant_service as asv
from services import llm_service
from utils.authz import login_required, role_required
from utils.common import clean_str, clean_text, json_error
from utils.db import get_db
from utils.limiter import rate_limit

logger = logging.getLogger(__name__)
assistant_bp = Blueprint("assistant", __name__, url_prefix="/assistant")

_PARAM_FIELDS = ("target_type", "project_id", "job_id", "pasted", "tone", "current_bio", "draft", "title", "details",
                 "skills", "category", "budget")


def _kinds(role):
    return asv.FREELANCER_KINDS if role == "FREELANCER" else asv.CLIENT_KINDS


def _saved_json(doc):
    return {"id": str(doc["_id"]), "kind": doc["kind"], "kind_label": asv.KIND_LABELS.get(doc["kind"], doc["kind"]),
            "title": doc.get("title"), "text": doc.get("text"), "origin": doc.get("origin"),
            "target": doc.get("target") or {}, "created_at": doc["created_at"].isoformat() if doc.get("created_at") else None}


@assistant_bp.route("/")
@login_required
@role_required("FREELANCER", "CLIENT")
def index():
    role = session["role"]
    projects = list(get_db().projects.find({"status": "OPEN"}, {"title": 1}).sort("created_at", -1).limit(50)) if role == "FREELANCER" else []
    return render_template("assistant_index.html", role=role, kinds=[(k, asv.KIND_LABELS[k]) for k in _kinds(role)],
                           tones=asv.TONES, projects=projects, status=llm_service.status(),
                           saved=[_saved_json(d) for d in asv.list_saved(session["user_id"])],
                           first=request.args.get("tab") if request.args.get("tab") in _kinds(role) else _kinds(role)[0])


@assistant_bp.route("/generate", methods=["POST"])
@login_required
@role_required("FREELANCER", "CLIENT")
@rate_limit("assistant_gen", 15, 60)
def generate():
    data = request.get_json(silent=True) or {}
    kind = clean_str(data.get("kind"), 30)
    params = {k: (clean_text(data.get(k), 5000) if k in ("pasted", "draft", "details", "current_bio") else clean_str(data.get(k), 200))
              for k in _PARAM_FIELDS}
    variant = data.get("variant") if isinstance(data.get("variant"), int) else 0
    result = asv.generate(session["user_id"], session["role"], kind, params, max(0, min(variant, 20)))
    if not result.get("ok"):
        return json_error(result.get("error", "Could not generate."), result.get("status", 400))
    return jsonify(result)


@assistant_bp.route("/save", methods=["POST"])
@login_required
@role_required("FREELANCER", "CLIENT")
@rate_limit("assistant_save", 30, 60)
def save():
    data = request.get_json(silent=True) or {}
    kind = clean_str(data.get("kind"), 30)
    if kind not in _kinds(session["role"]):
        return json_error("That tool is not available for your role.", 403)
    target = data.get("target") if isinstance(data.get("target"), dict) else {}
    new_id = asv.save_content(session["user_id"], kind, data.get("text"), clean_str(data.get("origin"), 10),
                              clean_str(data.get("tone"), 20), target)
    if not new_id:
        return json_error("Nothing to save.", 400)
    return jsonify({"ok": True, "id": new_id})


@assistant_bp.route("/saved")
@login_required
@role_required("FREELANCER", "CLIENT")
def saved():
    return jsonify({"ok": True, "items": [_saved_json(d) for d in asv.list_saved(session["user_id"])]})


@assistant_bp.route("/saved/<content_id>/delete", methods=["POST"])
@login_required
@role_required("FREELANCER", "CLIENT")
@rate_limit("assistant_del", 30, 60)
def delete(content_id):
    if not asv.delete_saved(session["user_id"], content_id):
        return json_error("Saved item not found.", 404)
    return jsonify({"ok": True})
