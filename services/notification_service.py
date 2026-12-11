"""
Notifications core (Phase 20). Every module calls notify(); the notification centre UI lives in
routes/notifications.py.

    notify(user_id, "message", "New message from Priya", body="...", link="/messages/<id>")

Types: recommendation, message, application, hired, deadline, milestone, review, system, moderation.
Stored in `notifications`; also pushed live to the user's Socket.IO room when real-time is running.
A user is never notified of their own action, and notifications to a user who blocked the sender are skipped
by the messaging module itself (not here).
"""

import logging

from bson import ObjectId

from utils.common import to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

TYPES = ("recommendation", "message", "application", "hired", "deadline", "milestone", "review", "system", "moderation")
_realtime_emit = None          # set by extensions.init_realtime(); callable(user_id_str, payload)


def set_realtime_emitter(func):
    global _realtime_emit
    _realtime_emit = func


def notify(user_id, ntype, title, body="", link="", meta=None):
    """Create one notification. Returns its id (str) or None if it could not be stored."""
    uid = to_oid(user_id) if not isinstance(user_id, ObjectId) else user_id
    if uid is None or ntype not in TYPES:
        return None
    try:
        doc = {"user_id": uid, "type": ntype, "title": str(title)[:160], "body": str(body)[:500],
               "link": link if (isinstance(link, str) and link.startswith("/") and not link.startswith("//")) else "",
               "meta": meta or {}, "read": False, "created_at": utcnow()}
        nid = get_db().notifications.insert_one(doc).inserted_id
    except Exception:
        logger.exception("Could not store notification for %s", user_id)
        return None
    if _realtime_emit:
        try:
            _realtime_emit(str(uid), {"id": str(nid), "type": ntype, "title": doc["title"], "body": doc["body"],
                                      "link": doc["link"], "unread": unread_count(uid)})
        except Exception:
            logger.debug("Realtime push failed", exc_info=True)
    return str(nid)


def unread_count(user_id):
    uid = to_oid(user_id) if not isinstance(user_id, ObjectId) else user_id
    if uid is None:
        return 0
    try:
        return get_db().notifications.count_documents({"user_id": uid, "read": False})
    except Exception:
        return 0


# ---- Phase 20: listing and read-state helpers used by routes/notifications.py -------------------------------------

def _iso(dt):
    from utils.common import aware
    dt = aware(dt)
    return dt.isoformat() if dt else None


def public_view(doc):
    """JSON-safe dict for one notification row."""
    return {"id": str(doc["_id"]), "type": doc.get("type", "system"), "title": doc.get("title", ""),
            "body": doc.get("body", ""), "link": doc.get("link", ""), "read": bool(doc.get("read")),
            "created_at": _iso(doc.get("created_at"))}


def list_notifications(user_id, unread_only=False, page=1, per_page=20):
    """(items, total) for one user, newest first. Always filtered by user_id."""
    uid = to_oid(user_id)
    if uid is None:
        return [], 0
    query = {"user_id": uid}
    if unread_only:
        query["read"] = False
    coll = get_db().notifications
    total = coll.count_documents(query)
    cursor = coll.find(query).sort([("created_at", -1), ("_id", -1)]).skip(max(0, page - 1) * per_page).limit(per_page)
    return list(cursor), total


def set_read(user_id, notification_id, read=True):
    """Mark one of the user's own notifications read/unread. False when it is not theirs or does not exist."""
    uid, nid = to_oid(user_id), to_oid(notification_id)
    if uid is None or nid is None:
        return False
    result = get_db().notifications.update_one({"_id": nid, "user_id": uid}, {"$set": {"read": bool(read)}})
    return result.matched_count > 0


def mark_all_read(user_id):
    uid = to_oid(user_id)
    if uid is None:
        return 0
    return get_db().notifications.update_many({"user_id": uid, "read": False}, {"$set": {"read": True}}).modified_count
