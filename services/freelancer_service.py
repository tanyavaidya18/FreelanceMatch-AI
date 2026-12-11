"""
Freelancer profile business logic for FreelanceMatch (Phase 4)
and freelancer search/browse logic (Phase 6).

Only writes to the `freelancers` collection (profile data) - never touches
`users.password_hash` or any authentication field.
"""

import re
from datetime import datetime, timezone
from bson import ObjectId
from bson.errors import InvalidId

from utils.db import get_db

URL_REGEX = re.compile(r"^https?://[^\s]+\.[^\s]+$", re.IGNORECASE)

PROFILE_FIELDS_PUBLIC = [
    "professional_title", "bio", "skills", "experience_years",
    "hourly_rate", "location", "availability", "category", "portfolio",
    "rating", "completed_projects",
]


def _to_object_id(id_str):
    try:
        return ObjectId(id_str)
    except (InvalidId, TypeError):
        return None


def get_freelancer_profile(user_id):
    """Return the freelancers document for this user_id, or None."""
    db = get_db()
    uid = _to_object_id(user_id)
    if uid is None:
        return None
    return db.freelancers.find_one({"user_id": uid})


def get_freelancer_dashboard_data(user_id):
    """
    Combine the user's name (from `users`) with their freelancer profile,
    plus a computed profile-completion percentage, for the dashboard.
    """
    db = get_db()
    uid = _to_object_id(user_id)
    user = db.users.find_one({"_id": uid}) if uid else None
    profile = get_freelancer_profile(user_id) or {}

    tracked_fields = [
        "professional_title", "bio", "skills", "experience_years",
        "hourly_rate", "location", "availability", "category",
    ]
    filled = 0
    for field in tracked_fields:
        value = profile.get(field)
        if value not in (None, "", [], 0):
            filled += 1
    completion = round((filled / len(tracked_fields)) * 100) if tracked_fields else 0
    completion_detail = None
    try:                                  # Phase 21: transparent weighted score (falls back to the Phase 4 ratio)
        from services.profile_service import completion as weighted_completion
        completion_detail = weighted_completion(profile, user_id)
        completion = completion_detail["percent"]
    except Exception:
        completion_detail = None

    return {
        "name": user.get("name") if user else None,
        "profile": profile,
        "completion": completion,
        "completion_detail": completion_detail,
    }


def validate_freelancer_profile_input(form):
    """
    Server-side validation for the freelancer profile edit form.
    Every field is optional except that, where provided, it must be well-formed.
    Returns a list of user-friendly error strings.
    """
    errors = []

    experience_years = form.get("experience_years", "").strip()
    if experience_years:
        try:
            value = float(experience_years)
            if value < 0:
                errors.append("Experience must be a non-negative number.")
        except ValueError:
            errors.append("Experience must be a number.")

    hourly_rate = form.get("hourly_rate", "").strip()
    if hourly_rate:
        try:
            value = float(hourly_rate)
            if value < 0:
                errors.append("Hourly rate must be a non-negative number.")
        except ValueError:
            errors.append("Hourly rate must be a number.")

    portfolio_raw = form.get("portfolio", "").strip()
    if portfolio_raw:
        links = [line.strip() for line in portfolio_raw.splitlines() if line.strip()]
        for link in links:
            if not URL_REGEX.match(link):
                errors.append(f"'{link}' is not a valid URL (must start with http:// or https://).")

    return errors


def update_freelancer_profile(user_id, form, extras=None):
    """
    Update the logged-in freelancer's own profile.
    Only ever updates the document whose user_id matches - the caller
    (route layer) is responsible for making sure user_id is the logged-in
    user's own id, so a freelancer can never edit someone else's profile.
    """
    db = get_db()
    uid = _to_object_id(user_id)
    if uid is None:
        return False

    skills_raw = form.get("skills", "")
    skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

    portfolio_raw = form.get("portfolio", "")
    portfolio = [line.strip() for line in portfolio_raw.splitlines() if line.strip()]

    experience_years = form.get("experience_years", "").strip()
    hourly_rate = form.get("hourly_rate", "").strip()

    update_doc = {
        "professional_title": form.get("professional_title", "").strip(),
        "bio": form.get("bio", "").strip(),
        "skills": skills,
        "experience_years": float(experience_years) if experience_years else 0,
        "hourly_rate": float(hourly_rate) if hourly_rate else None,
        "location": form.get("location", "").strip(),
        "availability": form.get("availability", "").strip(),
        "category": form.get("category", "").strip(),
        "portfolio": portfolio,
        "updated_at": datetime.now(timezone.utc),
    }
    if extras:                                  # Phase 21 fields, already validated by profile_service
        update_doc.update(extras)

    result = db.freelancers.update_one({"user_id": uid}, {"$set": update_doc})
    return result.matched_count > 0


def get_public_freelancer_profile(user_id):
    """
    Return only public-safe freelancer information for the given user_id,
    joined with their display name. Never includes password_hash, email,
    or any other authentication field.
    """
    db = get_db()
    uid = _to_object_id(user_id)
    if uid is None:
        return None

    user = db.users.find_one({"_id": uid, "role": "FREELANCER"})
    if user is None:
        return None
    profile = db.freelancers.find_one({"user_id": uid}) or {}
    privacy = user.get("privacy") or {}                       # Phase 24: defaults (no field) keep the old behaviour
    if user.get("status") == "DELETED" or privacy.get("public_profile") is False:
        return None

    public = {"user_id": str(uid), "name": user.get("name")}
    if privacy.get("show_email") is True:
        public["email"] = user.get("email")
    for field in PROFILE_FIELDS_PUBLIC:
        public[field] = profile.get(field)
    try:                                         # Phase 21: headline, experience, education, links, photo, portfolio
        from services.profile_service import public_freelancer_extras
        public.update(public_freelancer_extras(uid))
    except Exception:
        pass
    return public


def search_freelancers(filters, page=1, per_page=20):
    """
    Search/browse freelancers with filters and pagination.
    Uses MongoDB skip()/limit() - never loads the full collection into Python.

    filters keys (all optional): keyword, skill, category, location,
    min_experience, max_hourly_rate, availability
    """
    db = get_db()
    query = {}

    keyword = (filters.get("keyword") or "").strip()
    if keyword:
        pattern = {"$regex": re.escape(keyword), "$options": "i"}
        query["$or"] = [
            {"professional_title": pattern},
            {"bio": pattern},
            {"category": pattern},
            {"skills": pattern},
        ]

    skill = (filters.get("skill") or "").strip()
    if skill:
        query["skills"] = {"$regex": re.escape(skill), "$options": "i"}

    category = (filters.get("category") or "").strip()
    if category:
        query["category"] = {"$regex": re.escape(category), "$options": "i"}

    location = (filters.get("location") or "").strip()
    if location:
        query["location"] = {"$regex": re.escape(location), "$options": "i"}

    availability = (filters.get("availability") or "").strip()
    if availability:
        query["availability"] = availability

    availability_status = (filters.get("availability_status") or "").strip()
    if availability_status in ("Available", "Busy", "Unavailable"):          # Phase 21
        query["availability_status"] = availability_status

    min_experience = filters.get("min_experience")
    if min_experience not in (None, ""):
        query.setdefault("experience_years", {})["$gte"] = float(min_experience)

    max_hourly_rate = filters.get("max_hourly_rate")
    if max_hourly_rate not in (None, ""):
        query.setdefault("hourly_rate", {})["$lte"] = float(max_hourly_rate)

    hidden = [u["_id"] for u in db.users.find({"role": "FREELANCER", "$or": [{"privacy.public_profile": False},
                                                                            {"status": "DELETED"}]}, {"_id": 1})]
    if hidden:                                                # Phase 24: private / deleted profiles are not listed
        query["user_id"] = {"$nin": hidden}

    total = db.freelancers.count_documents(query)
    skip = max(page - 1, 0) * per_page
    cursor = db.freelancers.find(query).skip(skip).limit(per_page)

    results = []
    for profile in cursor:
        user = db.users.find_one({"_id": profile["user_id"]}, {"name": 1})
        results.append({
            "user_id": str(profile["user_id"]),
            "name": user.get("name") if user else "Unknown",
            "professional_title": profile.get("professional_title"),
            "skills": profile.get("skills", []),
            "experience_years": profile.get("experience_years"),
            "hourly_rate": profile.get("hourly_rate"),
            "location": profile.get("location"),
            "availability": profile.get("availability"),
            "availability_status": profile.get("availability_status"),
            "headline": profile.get("headline"),
            "rating": profile.get("rating") or 0,
            "review_count": profile.get("review_count") or 0,
            "photo_file_id": profile.get("photo_file_id"),
        })

    return results, total
