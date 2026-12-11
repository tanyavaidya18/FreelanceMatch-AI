"""
Blocking and reporting between users (Phases 20 and 24). Used by messaging, profiles and the account pages.

  block_user(blocker, blocked)       one-way block; idempotent
  unblock_user(blocker, blocked)
  is_blocked_between(a, b)           True if EITHER user blocked the other (messaging is then impossible)
  blocked_ids(user_id)               ids this user has blocked
  report_user(reporter, reported, reason, details, conversation_id=None)   -> report id; admins review them.
Reports never trigger an automatic ban: an administrator decides (see routes/admin_ai.py).
"""

from pymongo.errors import DuplicateKeyError

from utils.audit import audit
from utils.common import clean_str, clean_text, to_oid, utcnow
from utils.db import get_db

REPORT_REASONS = ("spam", "harassment", "scam_or_fraud", "inappropriate_content", "fake_profile", "other")


class SafetyError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def block_user(blocker_id, blocked_id):
    a, b = to_oid(blocker_id), to_oid(blocked_id)
    if a is None or b is None:
        raise SafetyError("Unknown user.")
    if a == b:
        raise SafetyError("You cannot block yourself.")
    db = get_db()
    if db.users.find_one({"_id": b}, {"_id": 1}) is None:
        raise SafetyError("Unknown user.")
    try:
        db.user_blocks.insert_one({"blocker_id": a, "blocked_id": b, "created_at": utcnow()})
    except DuplicateKeyError:
        return False
    if db.user_blocks.count_documents({"blocker_id": a, "blocked_id": b}) > 1:     # no unique index (e.g. mongomock)
        db.user_blocks.delete_one({"blocker_id": a, "blocked_id": b})
        return False
    audit("user_blocked", actor_id=a, target_type="user", target_id=b)
    return True


def unblock_user(blocker_id, blocked_id):
    a, b = to_oid(blocker_id), to_oid(blocked_id)
    if a is None or b is None:
        return False
    result = get_db().user_blocks.delete_one({"blocker_id": a, "blocked_id": b})
    if result.deleted_count:
        audit("user_unblocked", actor_id=a, target_type="user", target_id=b)
    return bool(result.deleted_count)


def is_blocked_between(user_a, user_b):
    a, b = to_oid(user_a), to_oid(user_b)
    if a is None or b is None:
        return False
    return get_db().user_blocks.count_documents(
        {"$or": [{"blocker_id": a, "blocked_id": b}, {"blocker_id": b, "blocked_id": a}]}, limit=1) > 0


def has_blocked(blocker_id, blocked_id):
    a, b = to_oid(blocker_id), to_oid(blocked_id)
    return bool(a and b and get_db().user_blocks.count_documents({"blocker_id": a, "blocked_id": b}, limit=1))


def blocked_ids(user_id):
    a = to_oid(user_id)
    if a is None:
        return []
    return [row["blocked_id"] for row in get_db().user_blocks.find({"blocker_id": a}, {"blocked_id": 1})]


def report_user(reporter_id, reported_id, reason, details="", conversation_id=None):
    reporter, reported = to_oid(reporter_id), to_oid(reported_id)
    if reporter is None or reported is None:
        raise SafetyError("Unknown user.")
    if reporter == reported:
        raise SafetyError("You cannot report yourself.")
    reason = clean_str(reason, 40)
    if reason not in REPORT_REASONS:
        raise SafetyError("Please choose a valid reason.")
    db = get_db()
    if db.users.find_one({"_id": reported}, {"_id": 1}) is None:
        raise SafetyError("Unknown user.")
    recent = db.user_reports.find_one({"reporter_id": reporter, "reported_id": reported, "status": "OPEN"})
    if recent:
        raise SafetyError("You have already reported this user; an administrator will review it.")
    doc = {"reporter_id": reporter, "reported_id": reported, "reason": reason, "details": clean_text(details, 1000),
           "conversation_id": to_oid(conversation_id) if conversation_id else None,
           "status": "OPEN", "created_at": utcnow()}
    report_id = db.user_reports.insert_one(doc).inserted_id
    audit("user_reported", actor_id=reporter, target_type="user", target_id=reported, meta={"reason": reason})
    return str(report_id)
