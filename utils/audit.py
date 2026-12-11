"""
Audit log (Phase 24): who did what, when. Append-only; nothing in the application updates or deletes rows.

    audit("login", actor_id=..., target_type="user", target_id=..., meta={"method": "password"})

Never put passwords, tokens, OTP codes or message bodies in `meta`. Failures to write the log are logged
but never break the request that triggered them.
"""

import logging

from flask import has_request_context, request, session

from utils.common import to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)
_FORBIDDEN_META_KEYS = {"password", "password_hash", "token", "otp", "code", "secret", "body"}


def audit(action, actor_id=None, target_type=None, target_id=None, meta=None, actor_role=None):
    try:
        if actor_id is None and has_request_context():
            actor_id = session.get("user_id")
            actor_role = actor_role or session.get("role")
        clean_meta = {k: v for k, v in (meta or {}).items() if k.lower() not in _FORBIDDEN_META_KEYS}
        get_db().audit_logs.insert_one({
            "actor_id": to_oid(actor_id) if isinstance(actor_id, str) else actor_id,
            "actor_role": actor_role,
            "action": action,
            "target_type": target_type,
            "target_id": str(target_id) if target_id is not None else None,
            "ip": request.remote_addr if has_request_context() else None,
            "meta": clean_meta,
            "created_at": utcnow(),
        })
    except Exception:                                   # auditing must never break the request
        logger.exception("Could not write audit log entry %s", action)


def log_activity(user_id, action, entity_type=None, entity_id=None, project_id=None, meta=None):
    """Row in `user_activity` (used for project activity history, usage analytics and growth charts)."""
    try:
        get_db().user_activity.insert_one({
            "user_id": to_oid(user_id) if isinstance(user_id, str) else user_id,
            "action": action,
            "entity_type": entity_type,
            "entity_id": str(entity_id) if entity_id is not None else None,
            "project_id": to_oid(project_id) if isinstance(project_id, str) else project_id,
            "meta": meta or {},
            "created_at": utcnow(),
        })
    except Exception:
        logger.exception("Could not write user_activity entry %s", action)
