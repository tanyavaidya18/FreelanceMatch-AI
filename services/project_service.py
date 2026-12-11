"""
Project business logic for FreelanceMatch (Phase 5) and project search
(Phase 6).

Ownership rule enforced everywhere here: a client can only ever modify a
project whose client_id equals their own user_id. Callers (routes) pass in
the logged-in user's id; this module never trusts a client_id from a form
or URL for write operations.

Client profile logic lives in services/client_service.py.
"""

import re
from datetime import datetime, timezone
from bson import ObjectId
from bson.errors import InvalidId

from utils.db import get_db

VALID_BUDGET_TYPES = ("FIXED", "HOURLY")
VALID_EXPERIENCE_LEVELS = ("ENTRY", "INTERMEDIATE", "EXPERT")
VALID_STATUSES = ("OPEN", "CLOSED", "IN_PROGRESS", "UNDER_REVIEW", "COMPLETED", "CANCELLED")   # Phase 22 adds the last four
CLIENT_SETTABLE_STATUSES = ("OPEN", "CLOSED")      # set_project_status: workspace statuses are driven by the contract


def _to_object_id(id_str):
    try:
        return ObjectId(id_str)
    except (InvalidId, TypeError):
        return None


# ---------------------------------------------------------------------------
# Project validation
# ---------------------------------------------------------------------------

def validate_project_input(form):
    """Server-side validation for project create/edit forms."""
    errors = []

    title = form.get("title", "").strip()
    if not title:
        errors.append("Project title is required.")

    description = form.get("description", "").strip()
    if not description:
        errors.append("Project description is required.")

    budget = form.get("budget", "").strip()
    if budget:
        try:
            value = float(budget)
            if value < 0:
                errors.append("Budget must be a non-negative number.")
        except ValueError:
            errors.append("Budget must be a number.")

    budget_type = form.get("budget_type", "").strip().upper()
    if budget_type and budget_type not in VALID_BUDGET_TYPES:
        errors.append("Budget type must be Fixed or Hourly.")

    experience_level = form.get("experience_level", "").strip().upper()
    if experience_level and experience_level not in VALID_EXPERIENCE_LEVELS:
        errors.append("Experience level must be Entry, Intermediate, or Expert.")

    deadline = form.get("deadline", "").strip()
    if deadline:
        try:
            datetime.strptime(deadline, "%Y-%m-%d")
        except ValueError:
            errors.append("Deadline must be a valid date (YYYY-MM-DD).")

    return errors


def _parse_project_form(form):
    skills_raw = form.get("required_skills", "")
    required_skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

    budget = form.get("budget", "").strip()
    deadline = form.get("deadline", "").strip()

    return {
        "title": form.get("title", "").strip(),
        "description": form.get("description", "").strip(),
        "required_skills": required_skills,
        "budget": float(budget) if budget else None,
        "budget_type": form.get("budget_type", "").strip().upper() or None,
        "experience_level": form.get("experience_level", "").strip().upper() or None,
        "category": form.get("category", "").strip(),
        "location": form.get("location", "").strip(),
        "deadline": deadline or None,
    }


# ---------------------------------------------------------------------------
# Project CRUD
# ---------------------------------------------------------------------------

def _screen_safely(project_id):
    """Phase 23B: queue risky postings for admin review. Must never block or alter posting."""
    try:
        from services import fraud_service
        fraud_service.screen_project(project_id)
    except Exception:
        pass


def create_project(client_user_id, form):
    db = get_db()
    uid = _to_object_id(client_user_id)
    if uid is None:
        return None

    now = datetime.now(timezone.utc)
    doc = _parse_project_form(form)
    doc.update({
        "client_id": uid,
        "status": "OPEN",
        "created_at": now,
        "updated_at": now,
    })
    result = db.projects.insert_one(doc)
    _screen_safely(result.inserted_id)
    return str(result.inserted_id)


def get_project_by_id(project_id):
    db = get_db()
    pid = _to_object_id(project_id)
    if pid is None:
        return None
    return db.projects.find_one({"_id": pid})


def get_projects_for_client(client_user_id):
    db = get_db()
    uid = _to_object_id(client_user_id)
    if uid is None:
        return []
    return list(db.projects.find({"client_id": uid}).sort("created_at", -1))


def update_project(project_id, client_user_id, form):
    """
    Update a project, but ONLY if it belongs to client_user_id.
    Returns True on success, False if not found or not owned by this client.
    """
    db = get_db()
    pid = _to_object_id(project_id)
    uid = _to_object_id(client_user_id)
    if pid is None or uid is None:
        return False

    doc = _parse_project_form(form)
    doc["updated_at"] = datetime.now(timezone.utc)

    result = db.projects.update_one(
        {"_id": pid, "client_id": uid},
        {"$set": doc},
    )
    if result.matched_count > 0:
        _screen_safely(pid)
    return result.matched_count > 0


def delete_project(project_id, client_user_id):
    """Delete a project, but ONLY if it belongs to client_user_id."""
    db = get_db()
    pid = _to_object_id(project_id)
    uid = _to_object_id(client_user_id)
    if pid is None or uid is None:
        return False

    result = db.projects.delete_one({"_id": pid, "client_id": uid})
    return result.deleted_count > 0


def set_project_status(project_id, client_user_id, status):
    if status not in CLIENT_SETTABLE_STATUSES:
        return False
    db = get_db()
    pid = _to_object_id(project_id)
    uid = _to_object_id(client_user_id)
    if pid is None or uid is None:
        return False
    if db.project_contracts.count_documents({"project_id": pid}, limit=1):
        return False                                  # a hired project's status belongs to its workspace
    result = db.projects.update_one(
        {"_id": pid, "client_id": uid},
        {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
    )
    return result.matched_count > 0


# ---------------------------------------------------------------------------
# Project search (Phase 6)
# ---------------------------------------------------------------------------

def search_projects(filters, page=1, per_page=20):
    """
    Search/browse OPEN projects (by default) with filters and pagination.
    Uses MongoDB skip()/limit() - never loads the full collection into Python.

    filters keys (all optional): keyword, category, skills, min_budget,
    max_budget, budget_type, experience_level, location, status
    """
    db = get_db()
    query = {}

    keyword = (filters.get("keyword") or "").strip()
    if keyword:
        pattern = {"$regex": re.escape(keyword), "$options": "i"}
        query["$or"] = [
            {"title": pattern},
            {"description": pattern},
            {"category": pattern},
        ]

    category = (filters.get("category") or "").strip()
    if category:
        query["category"] = {"$regex": re.escape(category), "$options": "i"}

    skills = (filters.get("skills") or "").strip()
    if skills:
        query["required_skills"] = {"$regex": re.escape(skills), "$options": "i"}

    budget_type = (filters.get("budget_type") or "").strip().upper()
    if budget_type in VALID_BUDGET_TYPES:
        query["budget_type"] = budget_type

    experience_level = (filters.get("experience_level") or "").strip().upper()
    if experience_level in VALID_EXPERIENCE_LEVELS:
        query["experience_level"] = experience_level

    location = (filters.get("location") or "").strip()
    if location:
        query["location"] = {"$regex": re.escape(location), "$options": "i"}

    status = (filters.get("status") or "").strip().upper()
    if status in VALID_STATUSES:
        query["status"] = status
    else:
        # Default: only show OPEN projects to browsers, unless a status was
        # explicitly requested (e.g. a client viewing their own CLOSED projects).
        query["status"] = "OPEN"

    min_budget = filters.get("min_budget")
    max_budget = filters.get("max_budget")
    if min_budget not in (None, "") or max_budget not in (None, ""):
        budget_range = {}
        if min_budget not in (None, ""):
            budget_range["$gte"] = float(min_budget)
        if max_budget not in (None, ""):
            budget_range["$lte"] = float(max_budget)
        query["budget"] = budget_range

    total = db.projects.count_documents(query)
    skip = max(page - 1, 0) * per_page
    cursor = db.projects.find(query).sort("created_at", -1).skip(skip).limit(per_page)
    results = list(cursor)

    return results, total
