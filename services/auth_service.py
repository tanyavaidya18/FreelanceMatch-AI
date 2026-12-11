"""
Authentication business logic for FreelanceMatch.
"""

import time
from datetime import datetime, timezone

from flask import has_app_context, current_app, session

from utils.db import get_db
from utils.security import hash_password, verify_password, normalize_email


class EmailAlreadyExistsError(Exception):
    pass


def find_user_by_email(email):
    db = get_db()
    return db.users.find_one({"email": normalize_email(email)})


def verification_required():
    """True when new accounts must verify their email before signing in (REQUIRE_EMAIL_VERIFICATION)."""
    if has_app_context():
        return bool(current_app.config.get("REQUIRE_EMAIL_VERIFICATION", False))
    from config import Config
    return bool(getattr(Config, "REQUIRE_EMAIL_VERIFICATION", False))


def is_email_verified(user):
    """Legacy accounts (no `email_verified` field) count as verified; only an explicit False is unverified."""
    return user.get("email_verified", True) is not False


def register_user(name, email, password, role, email_verified=None, google_sub=None):
    """Create the account. `email_verified=None` -> False only when verification is required (legacy-compatible)."""
    db = get_db()
    email = normalize_email(email)

    if db.users.find_one({"email": email}):
        raise EmailAlreadyExistsError()

    now = datetime.now(timezone.utc)
    user_doc = {
        "name": name.strip(), "email": email,
        "password_hash": hash_password(password), "role": role,
        "created_at": now, "updated_at": now,
    }
    if email_verified is None:
        email_verified = False if verification_required() else None
    if email_verified is not None:
        user_doc["email_verified"] = bool(email_verified)
    if google_sub:
        user_doc["google_sub"] = google_sub
    result = db.users.insert_one(user_doc)
    user_id = result.inserted_id

    if role == "FREELANCER":
        db.freelancers.insert_one({
            "user_id": user_id, "professional_title": "", "bio": "",
            "skills": [], "experience_years": 0, "hourly_rate": None,
            "location": "", "availability": "", "category": "",
            "portfolio": [], "rating": 0, "completed_projects": 0,
            "created_at": now, "updated_at": now,
        })
    elif role == "CLIENT":
        db.clients.insert_one({
            "user_id": user_id, "company_name": "", "bio": "",
            "industry": "", "location": "", "rating": 0,
            "total_projects": 0, "created_at": now, "updated_at": now,
        })

    return str(user_id)


def authenticate_user(email, password):
    user = find_user_by_email(email)
    if user is None:
        return None
    if not verify_password(user["password_hash"], password):
        return None
    return user


def start_session(user):
    """Fresh signed session after a successful sign-in (prevents fixation). `iat` lets a password change end old sessions."""
    session.clear()
    session.permanent = True
    session["user_id"] = str(user["_id"])
    session["name"] = user["name"]
    session["role"] = user["role"]
    now = time.time()
    session["iat"] = now
    session["last_seen"] = now


def set_password(user_id, new_password):
    """Store a new password hash and stamp `password_changed_at` (every older session becomes invalid)."""
    now = datetime.now(timezone.utc)
    return get_db().users.update_one({"_id": user_id}, {"$set": {
        "password_hash": hash_password(new_password), "password_changed_at": now, "updated_at": now}}).matched_count == 1
