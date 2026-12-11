"""
One-time tokens and 6-digit codes (Phase 24): email verification, password reset, login OTP.

Storage (`auth_tokens`): ONLY hashes are stored.
  token_hash  SHA-256 of the secret link token (secrets.token_urlsafe). The raw token exists only in the email.
  otp_hash    HMAC-SHA256(SECRET_KEY, user|kind|code) of the 6-digit code (a bare hash of 10**6 values would be
              trivially brute-forced offline; the keyed hash plus the attempt limit below is not).
  attempts    wrong-code counter; OTP_MAX_ATTEMPTS wrong tries lock the row (a new code must be requested).
  expires_at, used_at   single use: consuming sets used_at atomically, so replay and double-click both fail.
Issuing a new token of the same kind for the same user retires the older ones.
Nothing here logs or returns a secret except `issue()`, whose caller puts it into an email and nowhere else.
"""

import hashlib
import hmac
import secrets
from datetime import timedelta

from flask import current_app

from utils.common import aware, to_oid, utcnow
from utils.db import get_db

KINDS = ("verify_email", "reset_password", "login_otp")
OTP_MAX_ATTEMPTS = 5


def sha256_hex(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _otp_hash(user_id, kind, code):
    key = str(current_app.config.get("SECRET_KEY", "")).encode("utf-8")
    return hmac.new(key, f"{user_id}|{kind}|{code}".encode("utf-8"), hashlib.sha256).hexdigest()


def otp_ttl_minutes():
    return int(current_app.config.get("OTP_TTL_MINUTES", 10) or 10)


def issue(user_id, kind, ttl_minutes, with_otp=False, with_link=True):
    """Create a token (and/or code). Returns (raw_token_or_None, otp_or_None). Older unused tokens of that kind are removed."""
    if kind not in KINDS:
        raise ValueError("unknown token kind")
    uid = to_oid(user_id) if isinstance(user_id, str) else user_id
    now = utcnow()
    raw = secrets.token_urlsafe(32) if with_link else None
    otp = f"{secrets.randbelow(10 ** 6):06d}" if with_otp else None
    doc = {"user_id": uid, "kind": kind,
           "token_hash": sha256_hex(raw) if raw else None,
           "otp_hash": _otp_hash(uid, kind, otp) if otp else None,
           "attempts": 0, "used_at": None,
           "expires_at": now + timedelta(minutes=ttl_minutes), "created_at": now}
    coll = get_db().auth_tokens
    coll.delete_many({"user_id": uid, "kind": kind, "used_at": None})
    coll.insert_one(doc)
    return raw, otp


def _active_filter(extra):
    q = {"used_at": None, "expires_at": {"$gt": utcnow()}}
    q.update(extra)
    return q


def peek_token(raw, kind):
    """User id for a valid, unused, unexpired link token WITHOUT consuming it (to show a form); else None."""
    if not isinstance(raw, str) or not raw or len(raw) > 200:
        return None
    row = get_db().auth_tokens.find_one(_active_filter({"token_hash": sha256_hex(raw), "kind": kind}))
    return row["user_id"] if row else None


def consume_token(raw, kind):
    """Atomically mark the link token used. Returns the user id once, then None (replay, expiry, wrong kind)."""
    if not isinstance(raw, str) or not raw or len(raw) > 200:
        return None
    row = get_db().auth_tokens.find_one_and_update(
        _active_filter({"token_hash": sha256_hex(raw), "kind": kind}), {"$set": {"used_at": utcnow()}})
    return row["user_id"] if row else None


def verify_otp(user_id, kind, code):
    """-> 'ok' | 'invalid' | 'expired' | 'locked'. A correct code is single use. Wrong codes count toward the lock."""
    uid = to_oid(user_id) if isinstance(user_id, str) else user_id
    code = code.strip() if isinstance(code, str) else ""
    coll = get_db().auth_tokens
    row = coll.find_one({"user_id": uid, "kind": kind, "used_at": None, "otp_hash": {"$ne": None}},
                        sort=[("created_at", -1)])
    if row is None:
        return "invalid"
    if aware(row["expires_at"]) <= utcnow():
        return "expired"
    if row.get("attempts", 0) >= OTP_MAX_ATTEMPTS:
        return "locked"
    # count the attempt first (atomically, only while below the limit) so parallel guesses cannot exceed it
    claimed = coll.find_one_and_update({"_id": row["_id"], "used_at": None, "attempts": {"$lt": OTP_MAX_ATTEMPTS}},
                                       {"$inc": {"attempts": 1}})
    if claimed is None:
        return "locked"
    if not (code.isdigit() and len(code) == 6):
        return "invalid"
    if not hmac.compare_digest(row["otp_hash"], _otp_hash(uid, kind, code)):
        return "invalid"
    done = coll.update_one({"_id": row["_id"], "used_at": None}, {"$set": {"used_at": utcnow()}})
    return "ok" if done.modified_count == 1 else "invalid"


def invalidate(user_id, kind=None):
    uid = to_oid(user_id) if isinstance(user_id, str) else user_id
    q = {"user_id": uid, "used_at": None}
    if kind:
        q["kind"] = kind
    return get_db().auth_tokens.delete_many(q).deleted_count
