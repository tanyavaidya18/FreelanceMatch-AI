"""
Professional profiles (Phase 21): validation and parsing of the extended freelancer / client profile fields,
the transparent profile-completion score, profile photos and the public profile read models.

Freelancer fields added to the existing `freelancers` document (Phase 4 fields are untouched):
    headline            short tagline (<= 120)       (the Phase 4 `professional_title` stays the search field)
    availability_status "Available" | "Busy" | "Unavailable"   (the Phase 4 `availability` = Full-time/Part-time
                        stays as it was, so the search filter keeps working; both are shown)
    experience          [{title, company, start, end, description}]   start/end "YYYY-MM"; end "" = present
    education           [{school, degree, start, end}]
    certifications      [{name, issuer, year, url}]   entered by the user; the platform does NOT verify them
    github_url / linkedin_url / website_url           https URLs on github.com / linkedin.com / any https host
    photo_file_id       ObjectId of a `files` row (kind image, context profile_photo)
Client fields added to `clients`: website, company_size, photo_file_id (logo).

Every function takes the user id from the caller (the route passes session["user_id"]); nothing here trusts an id
from a form.
"""

import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from bson import ObjectId

from utils.common import clean_float, clean_str, clean_text, split_list, to_oid
from utils.db import get_db

AVAILABILITY_STATUSES = ("Available", "Busy", "Unavailable")
MAX_EXPERIENCE = 10
MAX_EDUCATION = 10
MAX_CERTIFICATIONS = 10
GITHUB_DOMAINS = ("github.com",)
LINKEDIN_DOMAINS = ("linkedin.com",)
_PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_YEAR = re.compile(r"^(19|20)\d{2}$")

# Transparent completion model: (key, label, weight, hint). Weights add up to 100.
COMPLETION_ITEMS = (
    ("photo", "Profile photo", 10, "Upload a clear photo."),
    ("headline", "Headline", 10, "Add a one-line headline."),
    ("about", "About you (at least 50 characters)", 10, "Write a short summary of your experience."),
    ("skills", "At least 3 skills", 15, "List the skills you want to be found for."),
    ("experience", "Work experience", 10, "Add at least one position."),
    ("education", "Education", 5, "Add your education."),
    ("rate", "Hourly rate", 5, "Set an hourly rate."),
    ("availability", "Availability", 5, "Say whether you are available."),
    ("portfolio", "At least one portfolio item", 15, "Add a portfolio item with images."),
    ("links", "GitHub, LinkedIn or website link", 5, "Link one of your profiles."),
    ("location", "Location", 5, "Add where you are based."),
    ("certifications", "Certifications", 5, "Add certifications (optional but counted)."),
)


class ProfileError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


# --------------------------------------------------------------------------- validation helpers
def normalize_url(value, domains=None, max_length=300):
    """
    A cleaned https URL or "" when empty. Raises ValueError("...") with a user-safe message when it is not an
    https URL, has credentials, or (when `domains` is given) is not on one of those domains / their subdomains.
    """
    value = clean_str(value, max_length + 1)
    if not value:
        return ""
    if len(value) > max_length:
        raise ValueError("That link is too long.")
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or "." not in host or parsed.username or parsed.password:
        raise ValueError("Links must start with https:// and be a valid address.")
    if re.search(r"\s", value):
        raise ValueError("Links cannot contain spaces.")
    if domains and not any(host == d or host.endswith("." + d) for d in domains):
        raise ValueError("That link must be on " + " or ".join(domains) + ".")
    return value


def _rows(form, prefix, fields, limit):
    """Rows from parallel list fields (prefix_field) with fully blank rows dropped."""
    columns = {f: form.getlist(f"{prefix}_{f}") if hasattr(form, "getlist") else list(form.get(f"{prefix}_{f}", []))
               for f in fields}
    count = max((len(v) for v in columns.values()), default=0)
    rows = []
    for i in range(min(count, 50)):
        row = {f: (columns[f][i] if i < len(columns[f]) else "") for f in fields}
        row = {f: (clean_text(v, 500) if f == "description" else clean_str(v, 150)) for f, v in row.items()}
        if any(row.values()):
            rows.append(row)
    return rows[:limit], len(rows) > limit


def _period_error(label, value):
    if value and not _PERIOD.match(value):
        return f"{label} must be a month like 2023-06."
    return None


def parse_experience(form):
    rows, too_many = _rows(form, "exp", ("title", "company", "start", "end", "description"), MAX_EXPERIENCE)
    errors = [f"You can add at most {MAX_EXPERIENCE} positions."] if too_many else []
    for row in rows:
        if not row["title"] or not row["company"]:
            errors.append("Each position needs a title and a company.")
        for label, key in (("Start date", "start"), ("End date", "end")):
            err = _period_error(label, row[key])
            if err:
                errors.append(err)
        if row["start"] and row["end"] and _PERIOD.match(row["start"]) and _PERIOD.match(row["end"]) \
                and row["end"] < row["start"]:
            errors.append("A position cannot end before it starts.")
    return rows, list(dict.fromkeys(errors))


def parse_education(form):
    rows, too_many = _rows(form, "edu", ("school", "degree", "start", "end"), MAX_EDUCATION)
    errors = [f"You can add at most {MAX_EDUCATION} education entries."] if too_many else []
    for row in rows:
        if not row["school"]:
            errors.append("Each education entry needs a school.")
        for label, key in (("Start date", "start"), ("End date", "end")):
            err = _period_error(label, row[key])
            if err:
                errors.append(err)
    return rows, list(dict.fromkeys(errors))


def parse_certifications(form):
    rows, too_many = _rows(form, "cert", ("name", "issuer", "year", "url"), MAX_CERTIFICATIONS)
    errors = [f"You can add at most {MAX_CERTIFICATIONS} certifications."] if too_many else []
    for row in rows:
        if not row["name"]:
            errors.append("Each certification needs a name.")
        if row["year"] and not _YEAR.match(row["year"]):
            errors.append("Certification year must be a four-digit year.")
        try:
            row["url"] = normalize_url(row["url"])
        except ValueError as exc:
            errors.append("Certification link: " + str(exc))
    return rows, list(dict.fromkeys(errors))


def parse_freelancer_extras(form):
    """
    Parse the Phase 21 part of the freelancer profile form (only when it contains the `profile_v2` marker, so the
    Phase 4 form/tests that post only the old fields keep working). Returns (update_dict, errors, view_dict):
    `view_dict` is what to re-display when there are errors.
    """
    if not form.get("profile_v2"):
        return {}, [], {}
    errors, update = [], {}
    update["headline"] = clean_str(form.get("headline"), 120)
    status = clean_str(form.get("availability_status"), 20)
    if status and status not in AVAILABILITY_STATUSES:
        errors.append("Availability must be Available, Busy or Unavailable.")
        status = ""
    update["availability_status"] = status
    for key, domains, label in (("github_url", GITHUB_DOMAINS, "GitHub"), ("linkedin_url", LINKEDIN_DOMAINS, "LinkedIn"),
                                ("website_url", None, "Website")):
        raw = form.get(key, "")
        try:
            update[key] = normalize_url(raw, domains)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            update[key] = clean_str(raw, 300)
    for key, parser in (("experience", parse_experience), ("education", parse_education),
                        ("certifications", parse_certifications)):
        rows, errs = parser(form)
        update[key] = rows
        errors.extend(errs)
    return update, errors, dict(update)


# --------------------------------------------------------------------------- client profile
def validate_client_profile_input(form):
    """Returns (errors, extras) for the client profile form; extras = validated Phase 21 fields."""
    errors, extras = [], {}
    try:
        extras["website"] = normalize_url(form.get("website", ""))
    except ValueError as exc:
        errors.append("Website: " + str(exc))
        extras["website"] = clean_str(form.get("website", ""), 300)
    size = clean_str(form.get("company_size"), 30)
    extras["company_size"] = size
    return errors, extras


# --------------------------------------------------------------------------- photo
def set_profile_photo(user_id, role, file_doc):
    """Attach an uploaded image as the user's photo; the previous photo file is deleted."""
    uid = to_oid(user_id)
    coll = get_db().freelancers if role == "FREELANCER" else get_db().clients
    old = coll.find_one({"user_id": uid}, {"photo_file_id": 1})
    coll.update_one({"user_id": uid}, {"$set": {"photo_file_id": file_doc["_id"],
                                                "updated_at": datetime.now(timezone.utc)}})
    if old and old.get("photo_file_id"):
        from utils.uploads import delete_file
        previous = get_db().files.find_one({"_id": old["photo_file_id"], "owner_id": uid})
        if previous:
            delete_file(previous)


def remove_profile_photo(user_id, role):
    uid = to_oid(user_id)
    coll = get_db().freelancers if role == "FREELANCER" else get_db().clients
    old = coll.find_one({"user_id": uid}, {"photo_file_id": 1})
    if old and old.get("photo_file_id"):
        previous = get_db().files.find_one({"_id": old["photo_file_id"], "owner_id": uid})
        if previous:
            from utils.uploads import delete_file
            delete_file(previous)
        coll.update_one({"user_id": uid}, {"$set": {"photo_file_id": None}})
        return True
    return False


# --------------------------------------------------------------------------- completion
def completion(profile, user_id=None):
    """
    Weighted profile completion. Returns {"percent": int, "items": [{key,label,weight,done,hint}], "missing": [...]}.
    Rules are the COMPLETION_ITEMS table above (weights sum to 100); nothing is hidden or estimated.
    """
    profile = profile or {}
    portfolio_count = 0
    if user_id is not None and to_oid(str(user_id)):
        try:
            portfolio_count = get_db().portfolios.count_documents({"user_id": to_oid(str(user_id))})
        except Exception:
            portfolio_count = 0
    skills = profile.get("skills") or []
    checks = {
        "photo": bool(profile.get("photo_file_id")),
        "headline": bool((profile.get("headline") or profile.get("professional_title") or "").strip()),
        "about": len((profile.get("bio") or "").strip()) >= 50,
        "skills": len(skills) >= 3,
        "experience": bool(profile.get("experience")),
        "education": bool(profile.get("education")),
        "rate": bool(profile.get("hourly_rate")),
        "availability": bool(profile.get("availability_status") or profile.get("availability")),
        "portfolio": portfolio_count >= 1,
        "links": bool(profile.get("github_url") or profile.get("linkedin_url") or profile.get("website_url")
                      or profile.get("portfolio")),
        "location": bool((profile.get("location") or "").strip()),
        "certifications": bool(profile.get("certifications")),
    }
    items, total = [], 0
    for key, label, weight, hint in COMPLETION_ITEMS:
        done = bool(checks[key])
        total += weight if done else 0
        items.append({"key": key, "label": label, "weight": weight, "done": done, "hint": hint})
    return {"percent": total, "items": items, "missing": [i for i in items if not i["done"]]}


# --------------------------------------------------------------------------- read models
def public_freelancer_extras(user_id):
    """Extra public data for the public freelancer page: new profile fields, portfolio items, reviews, stats."""
    uid = to_oid(str(user_id))
    db = get_db()
    profile = db.freelancers.find_one({"user_id": uid}) or {}
    extras = {k: profile.get(k) for k in ("headline", "availability_status", "experience", "education",
                                          "certifications", "github_url", "linkedin_url", "website_url",
                                          "photo_file_id", "review_count")}
    extras["experience"] = extras["experience"] or []
    extras["education"] = extras["education"] or []
    extras["certifications"] = extras["certifications"] or []
    extras["portfolio_items"] = list(db.portfolios.find({"user_id": uid}).sort("created_at", -1).limit(30))
    return extras


def public_client_profile(user_id):
    """Public-safe client page data, or None when the id is not a client."""
    uid = to_oid(str(user_id))
    if uid is None:
        return None
    db = get_db()
    user = db.users.find_one({"_id": uid, "role": "CLIENT"}, {"name": 1, "status": 1, "privacy": 1, "email": 1})
    if user is None or user.get("status") in ("DELETED",) or (user.get("privacy") or {}).get("public_profile") is False:
        return None
    profile = db.clients.find_one({"user_id": uid}) or {}
    completed = list(db.projects.find({"client_id": uid, "status": "COMPLETED"},
                                      {"title": 1, "category": 1, "updated_at": 1}).sort("updated_at", -1).limit(10))
    return {
        "user_id": str(uid), "name": user.get("name"),
        "email": user.get("email") if (user.get("privacy") or {}).get("show_email") is True else None,
        "company_name": profile.get("company_name") or "", "industry": profile.get("industry") or "",
        "location": profile.get("location") or "", "bio": profile.get("bio") or "",
        "website": profile.get("website") or "", "company_size": profile.get("company_size") or "",
        "photo_file_id": profile.get("photo_file_id"), "rating": profile.get("rating") or 0,
        "review_count": profile.get("review_count") or 0,
        "total_projects": profile.get("total_projects") or 0,
        "open_projects": db.projects.count_documents({"client_id": uid, "status": "OPEN"}),
        "previous_projects": completed,
        "hires": db.project_contracts.count_documents({"client_id": uid}),
        "completed_hires": db.project_contracts.count_documents({"client_id": uid, "status": "COMPLETED"}),
    }
