"""
Account management (Phase 24): password change, login-OTP and privacy settings, JSON export of one's own data,
ACCOUNT DELETION (anonymisation), and the manual moderation actions an administrator may take.

ACCOUNT DELETION - exactly what happens (delete_account):
  users doc      status=DELETED, deleted_at; name -> "Deleted user"; email -> "deleted-<random>@deleted.invalid"
                 (random, NOT derived from the old address, so it cannot be reversed); password_hash replaced by the hash of a
                 random value; google_sub, privacy, login_otp_enabled removed; password_changed_at set (other sessions die).
  profile docs   `freelancers` / `clients`: bio, headline, title, skills, location, links, experience/education/
                 certifications, rate, photo and portfolio fields cleared (the row stays so counters/joins keep working).
  DELETED rows   resumes, portfolios, notifications, chatbot_history, skill_gap_reports, auth_tokens, saved_projects,
                 saved_freelancers, assistant drafts, blocks this user created, and every uploaded file the user owns
                 (bytes removed from disk through utils.uploads.delete_file + the `files` row).
  KEPT           applications, contracts, workspaces, reviews, conversations and messages exist for the OTHER party's records.
                 They now show "Deleted user" because they join to the anonymised users row. Message text the user wrote stays
                 visible to the other participant (documented limitation). Reports about the user stay for moderation.
  NEVER touched  dataset collections (api_jobs, ml_*), other users' data. ADMIN accounts cannot be deleted here.
The audit log records the deletion (actor, role, counts) but no personal data.
"""

import logging
import secrets

from utils.audit import audit
from utils.common import clean_str, clean_text, to_oid, utcnow
from utils.db import get_db
from utils.security import hash_password, is_strong_password, verify_password

logger = logging.getLogger(__name__)

MAX_EXPORT_ROWS = 2000
DELETED_NAME = "Deleted user"
REPORT_ACTIONS = ("REVIEWED", "DISMISSED", "ACTION_TAKEN")


class AccountError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def get_user(user_id):
    oid = to_oid(user_id) if isinstance(user_id, str) else user_id
    return get_db().users.find_one({"_id": oid}) if oid else None


# ----------------------------------------------------------------------------------------------- password etc.
def change_password(user_id, current_password, new_password, confirm):
    """Re-authenticates with the current password. Raises AccountError with a user-facing message."""
    user = get_user(user_id)
    if user is None or not isinstance(current_password, str) or not verify_password(user["password_hash"], current_password):
        raise AccountError("Your current password is not correct.")
    if not isinstance(new_password, str) or new_password != confirm:
        raise AccountError("The new passwords do not match.")
    ok, message = is_strong_password(new_password)
    if not ok:
        raise AccountError(message)
    if verify_password(user["password_hash"], new_password):
        raise AccountError("Choose a password you are not already using.")
    from services.auth_service import set_password
    set_password(user["_id"], new_password)
    from services import auth_token_service
    auth_token_service.invalidate(user["_id"])
    audit("password_changed", actor_id=user["_id"], actor_role=user.get("role"), target_type="user", target_id=user["_id"])


def set_login_otp(user_id, enabled, current_password):
    user = get_user(user_id)
    if user is None or not isinstance(current_password, str) or not verify_password(user["password_hash"], current_password):
        raise AccountError("Your password is not correct.")
    get_db().users.update_one({"_id": user["_id"]}, {"$set": {"login_otp_enabled": bool(enabled), "updated_at": utcnow()}})
    audit("login_otp_enabled" if enabled else "login_otp_disabled", actor_id=user["_id"], actor_role=user.get("role"),
          target_type="user", target_id=user["_id"])


def set_privacy(user_id, show_email, public_profile):
    oid = to_oid(user_id)
    get_db().users.update_one({"_id": oid}, {"$set": {"privacy.show_email": bool(show_email),
                                                      "privacy.public_profile": bool(public_profile),
                                                      "updated_at": utcnow()}})
    audit("privacy_updated", actor_id=oid, target_type="user", target_id=oid,
          meta={"show_email": bool(show_email), "public_profile": bool(public_profile)})


def privacy_of(user):
    p = (user or {}).get("privacy") or {}
    return {"show_email": bool(p.get("show_email", False)), "public_profile": bool(p.get("public_profile", True))}


def blocked_users(user_id):
    db = get_db()
    rows = list(db.user_blocks.find({"blocker_id": to_oid(user_id)}).sort("created_at", -1).limit(200))
    names = {u["_id"]: u.get("name") for u in db.users.find({"_id": {"$in": [r["blocked_id"] for r in rows]}}, {"name": 1})}
    return [{"id": str(r["blocked_id"]), "name": names.get(r["blocked_id"]) or DELETED_NAME, "since": r.get("created_at")} for r in rows]


def my_reports(user_id):
    db = get_db()
    rows = list(db.user_reports.find({"reporter_id": to_oid(user_id)}).sort("created_at", -1).limit(100))
    names = {u["_id"]: u.get("name") for u in db.users.find({"_id": {"$in": [r["reported_id"] for r in rows]}}, {"name": 1})}
    return [{"id": str(r["_id"]), "about": names.get(r["reported_id"]) or DELETED_NAME, "reason": r.get("reason"),
             "status": r.get("status"), "created_at": r.get("created_at")} for r in rows]


# ----------------------------------------------------------------------------------------------- export
def export_user_data(user_id):
    """Everything this account owns, nothing about anybody else (other people appear only as ids)."""
    from utils.common import serialize
    db, uid = get_db(), to_oid(user_id)
    user = db.users.find_one({"_id": uid}) or {}

    def rows(coll, query, fields=None, sort=("created_at", -1)):
        cur = db[coll].find(query, fields).sort(*sort) if sort else db[coll].find(query, fields)
        return serialize(list(cur.limit(MAX_EXPORT_ROWS)))

    conv_ids = [c["_id"] for c in db.conversations.find({"participants": uid}, {"_id": 1}).limit(MAX_EXPORT_ROWS)]
    data = {
        "exported_at": utcnow(),
        "account": {k: user.get(k) for k in ("name", "email", "role", "status", "email_verified", "created_at",
                                             "login_otp_enabled", "privacy", "password_changed_at")},
        "freelancer_profile": rows("freelancers", {"user_id": uid}, sort=None),
        "client_profile": rows("clients", {"user_id": uid}, sort=None),
        "projects_posted": rows("projects", {"client_id": uid}),
        "applications": rows("applications", {"freelancer_id": uid}),
        "contracts": rows("project_contracts", {"$or": [{"client_id": uid}, {"freelancer_id": uid}]}),
        "reviews_written": rows("reviews", {"reviewer_id": uid}),
        "reviews_received": rows("reviews", {"reviewee_id": uid}),
        "portfolio": rows("portfolios", {"user_id": uid}),
        "resumes": rows("resumes", {"user_id": uid}),
        "notifications": rows("notifications", {"user_id": uid}),
        "chatbot_history": rows("chatbot_history", {"user_id": uid}),
        "skill_gap_reports": rows("skill_gap_reports", {"user_id": uid}),
        "messages": rows("messages", {"conversation_id": {"$in": conv_ids}}, sort=("created_at", 1)) if conv_ids else [],
        "blocked_users": rows("user_blocks", {"blocker_id": uid}),
        "reports_filed": rows("user_reports", {"reporter_id": uid}),
        "uploaded_files": rows("files", {"owner_id": uid}, {"stored_name": 0}),
    }
    for key in ("password_hash", "google_sub"):
        data["account"].pop(key, None)
    audit("data_exported", actor_id=uid, target_type="user", target_id=uid)
    return serialize(data)


# ----------------------------------------------------------------------------------------------- deletion
_FREELANCER_CLEAR = {"bio": "", "headline": "", "professional_title": "", "skills": [], "location": "", "availability": "",
                     "availability_status": "", "category": "", "hourly_rate": None, "experience": [], "education": [],
                     "certifications": [], "portfolio": [], "github_url": "", "linkedin_url": "", "website_url": "",
                     "photo_file_id": None}
_CLIENT_CLEAR = {"bio": "", "company_name": "", "industry": "", "location": "", "website": "", "company_size": "",
                 "photo_file_id": None}


def delete_account(user_id, password):
    """Verify the password, then anonymise. Returns a dict of counts. Raises AccountError."""
    db = get_db()
    user = get_user(user_id)
    if user is None or user.get("status") == "DELETED":
        raise AccountError("This account cannot be deleted.")
    if user.get("role") == "ADMIN":
        raise AccountError("Administrator accounts cannot be deleted from here.")
    if not isinstance(password, str) or not verify_password(user["password_hash"], password):
        raise AccountError("Your password is not correct.")
    uid, now = user["_id"], utcnow()
    counts = {}

    from utils.uploads import delete_file
    removed = 0
    for doc in list(db.files.find({"owner_id": uid})):
        try:
            delete_file(doc)
            removed += 1
        except Exception:
            logger.exception("Could not remove an uploaded file during account deletion")
    counts["files"] = removed

    for coll, field in (("resumes", "user_id"), ("portfolios", "user_id"), ("notifications", "user_id"),
                        ("chatbot_history", "user_id"), ("skill_gap_reports", "user_id"), ("auth_tokens", "user_id"),
                        ("saved_projects", "user_id"), ("saved_freelancers", "user_id"), ("user_blocks", "blocker_id")):
        try:
            counts[coll] = db[coll].delete_many({field: uid}).deleted_count
        except Exception:
            logger.exception("Deleting %s failed", coll)
    try:                                                      # assistant drafts (Phase 19), if the collection exists
        counts["assistant_drafts"] = db.assistant_drafts.delete_many({"user_id": uid}).deleted_count
    except Exception:
        pass

    db.freelancers.update_one({"user_id": uid}, {"$set": dict(_FREELANCER_CLEAR, updated_at=now)})
    db.clients.update_one({"user_id": uid}, {"$set": dict(_CLIENT_CLEAR, updated_at=now)})
    db.users.update_one({"_id": uid}, {
        "$set": {"status": "DELETED", "deleted_at": now, "name": DELETED_NAME,
                 "email": f"deleted-{secrets.token_hex(12)}@deleted.invalid",
                 "password_hash": hash_password(secrets.token_urlsafe(32)),
                 "password_changed_at": now, "updated_at": now, "email_verified": False},
        "$unset": {"google_sub": "", "privacy": "", "login_otp_enabled": ""}})
    audit("account_deleted", actor_id=uid, actor_role=user.get("role"), target_type="user", target_id=uid, meta=counts)
    return counts


# ----------------------------------------------------------------------------------------------- admin actions
def _admin_target(admin_id, user_id):
    target = get_user(user_id)
    if target is None:
        raise AccountError("Unknown user.")
    if target.get("role") == "ADMIN":
        raise AccountError("Administrator accounts cannot be suspended here.")
    if str(target["_id"]) == str(admin_id):
        raise AccountError("You cannot suspend yourself.")
    return target


def suspend_user(admin_id, user_id, reason):
    """Manual, explicit admin action only. Nothing in the application calls this automatically."""
    target = _admin_target(admin_id, user_id)
    if target.get("status") == "DELETED":
        raise AccountError("This account was deleted by its owner.")
    reason = clean_text(reason, 300)
    if not reason:
        raise AccountError("Please write the reason for the suspension.")
    now = utcnow()
    get_db().users.update_one({"_id": target["_id"]}, {"$set": {"status": "SUSPENDED", "suspended_at": now,
                                                                "suspended_by": to_oid(admin_id), "suspend_reason": reason,
                                                                "updated_at": now}})
    audit("user_suspended", actor_id=admin_id, actor_role="ADMIN", target_type="user", target_id=target["_id"],
          meta={"reason": reason})


def reactivate_user(admin_id, user_id):
    target = _admin_target(admin_id, user_id)
    if target.get("status") != "SUSPENDED":
        raise AccountError("This account is not suspended.")
    get_db().users.update_one({"_id": target["_id"]}, {"$set": {"status": "ACTIVE", "updated_at": utcnow()},
                                                      "$unset": {"suspended_at": "", "suspended_by": "", "suspend_reason": ""}})
    audit("user_reactivated", actor_id=admin_id, actor_role="ADMIN", target_type="user", target_id=target["_id"])


def set_report_status(admin_id, report_id, status, note=""):
    status = clean_str(status, 20)
    oid = to_oid(report_id)
    if status not in REPORT_ACTIONS or oid is None:
        raise AccountError("Invalid report action.")
    now = utcnow()
    res = get_db().user_reports.update_one({"_id": oid}, {"$set": {
        "status": status, "reviewed_by": to_oid(admin_id), "reviewed_at": now, "admin_note": clean_text(note, 500), "updated_at": now}})
    if not res.matched_count:
        raise AccountError("Report not found.")
    audit("report_reviewed", actor_id=admin_id, actor_role="ADMIN", target_type="user_report", target_id=oid,
          meta={"status": status})
