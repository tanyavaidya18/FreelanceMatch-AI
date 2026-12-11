"""
Client profile business logic for FreelanceMatch (Phase 5).
Only writes to the `clients` collection - never touches
`users.password_hash` or any authentication field.
"""

from datetime import datetime, timezone
from bson import ObjectId
from bson.errors import InvalidId

from utils.db import get_db


def _to_object_id(id_str):
    try:
        return ObjectId(id_str)
    except (InvalidId, TypeError):
        return None


def get_client_profile(user_id):
    db = get_db()
    uid = _to_object_id(user_id)
    if uid is None:
        return None
    return db.clients.find_one({"user_id": uid})


def get_client_dashboard_data(user_id):
    db = get_db()
    uid = _to_object_id(user_id)
    user = db.users.find_one({"_id": uid}) if uid else None
    profile = get_client_profile(user_id) or {}
    project_count = db.projects.count_documents({"client_id": uid}) if uid else 0
    return {
        "name": user.get("name") if user else None,
        "profile": profile,
        "project_count": project_count,
    }


def update_client_profile(user_id, form, extras=None):
    """
    Update the logged-in client's own profile. The caller (route layer) is
    responsible for making sure user_id is the logged-in user's own id.
    """
    db = get_db()
    uid = _to_object_id(user_id)
    if uid is None:
        return False

    update_doc = {
        "company_name": form.get("company_name", "").strip(),
        "bio": form.get("bio", "").strip(),
        "industry": form.get("industry", "").strip(),
        "location": form.get("location", "").strip(),
        "updated_at": datetime.now(timezone.utc),
    }
    if extras:                                   # Phase 21: website, company_size (validated by profile_service)
        update_doc.update(extras)
    result = db.clients.update_one({"user_id": uid}, {"$set": update_doc})
    return result.matched_count > 0
