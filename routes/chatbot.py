"""Chatbot routes (Phase 17). JSON only; CSRF via the X-CSRF-Token header (FM.api); rate-limited; length-limited."""

import logging

from flask import Blueprint, jsonify, request, session

from services import chatbot_service as cb
from services import llm_service
from utils.authz import login_required
from utils.common import json_error
from utils.limiter import rate_limit

logger = logging.getLogger(__name__)
chatbot_bp = Blueprint("chatbot", __name__, url_prefix="/chatbot")


def _role_ok():
    return session.get("role") in ("FREELANCER", "CLIENT")


@chatbot_bp.route("/message", methods=["POST"])
@login_required
@rate_limit("chatbot", 30, 60)
def message():
    if not _role_ok():
        return json_error("The assistant is not available for this account.", 403)
    data = request.get_json(silent=True) or {}
    text = data.get("message")
    if not isinstance(text, str) or not text.strip():
        return json_error("Type a message first.", 400)
    text = " ".join(text.split())
    if len(text) > cb.MAX_LEN:
        return json_error(f"Please keep messages under {cb.MAX_LEN} characters.", 400)
    context = data.get("context") if isinstance(data.get("context"), dict) else {}
    try:
        reply = cb.answer(session["user_id"], session["role"], text, {"project_id": str(context.get("project_id") or "")[:24]})
    except Exception:
        logger.exception("chatbot answer failed")
        return json_error("Something went wrong. Please try again.", 500)
    cb.record(session["user_id"], session["role"], text, reply)
    return jsonify({"ok": True, **reply, "suggestions": cb.SUGGESTIONS[session["role"]][:4]})


@chatbot_bp.route("/history")
@login_required
@rate_limit("chatbot_hist", 60, 60)
def history():
    if not _role_ok():
        return json_error("Not available.", 403)
    status = llm_service.status()
    return jsonify({"ok": True, "messages": cb.history(session["user_id"]), "suggestions": cb.SUGGESTIONS[session["role"]],
                    "provider": status["provider"], "provider_label": status["label"]})


@chatbot_bp.route("/clear", methods=["POST"])
@login_required
@rate_limit("chatbot_clear", 10, 60)
def clear():
    if not _role_ok():
        return json_error("Not available.", 403)
    return jsonify({"ok": True, "deleted": cb.clear(session["user_id"])})
