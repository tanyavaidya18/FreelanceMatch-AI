"""
Application & hiring workflow for FreelanceMatch (Phase 12).

One document in the existing `applications` collection = one freelancer applying to one project:

    _id                       the application id
    project_id                ObjectId of the project            (set from the URL, validated)
    freelancer_id             ObjectId of the freelancer's USER id (always taken from the session)
    project_title             snapshot of the title at apply time (so the row survives a deleted project)
    proposal                  free text
    proposed_rate             number; meaning depends on rate_type
    rate_type                 "FIXED" (total price) or "HOURLY" - copied from the project, never from the form
    estimated_duration_value  integer
    estimated_duration_unit   "DAYS" | "WEEKS" | "MONTHS"
    estimated_duration_days   the same duration in days (for sorting / comparison)
    status                    PENDING | SHORTLISTED | ACCEPTED | REJECTED | WITHDRAWN
    client_response           the client's most recent note (shown to the freelancer), or ""
    status_history            [{status, changed_at, changed_by_role, note}] - append-only
    applied_at / created_at   same instant (applied_at is required by the Phase 1 schema validator)
    updated_at

Rules
-----
* ONE application per freelancer per project, ever. There is no resubmission workflow, so a
  withdrawn application stays WITHDRAWN and blocks a new one. Enforced twice: an explicit check and
  a unique index on (project_id, freelancer_id).
* Status transitions (who may do what):

      PENDING      -> SHORTLISTED | ACCEPTED | REJECTED   (project owner)
      PENDING      -> WITHDRAWN                           (the freelancer)
      SHORTLISTED  -> ACCEPTED | REJECTED                 (project owner)
      SHORTLISTED  -> WITHDRAWN                           (the freelancer)
      ACCEPTED / REJECTED / WITHDRAWN                     final - nothing can change them

* Admins can read everything but cannot change an application (the existing admin role is read-only
  for projects/recommendations, so Phase 12 follows the same rule).
* This module never deletes anything and never touches `projects`, `api_jobs` or the recommendation
  collections. Accepting an application does NOT change the project's own status.
* Every write re-checks ownership here as well as in the route: the freelancer id comes from the
  session, the client is verified by comparing the project's client_id, and status changes are done
  with a single conditional update so two simultaneous requests cannot both win.
"""

import logging
import math
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from models.schemas import APPLICATIONS_VALIDATOR
from services.freelancer_service import get_public_freelancer_profile
from utils.db import get_db

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Statuses and transitions
# ---------------------------------------------------------------------------
PENDING = "PENDING"
SHORTLISTED = "SHORTLISTED"
ACCEPTED = "ACCEPTED"
REJECTED = "REJECTED"
WITHDRAWN = "WITHDRAWN"

ALL_STATUSES = (PENDING, SHORTLISTED, ACCEPTED, REJECTED, WITHDRAWN)
STATUS_LABELS = {PENDING: "Pending", SHORTLISTED: "Shortlisted", ACCEPTED: "Accepted",
                 REJECTED: "Rejected", WITHDRAWN: "Withdrawn"}

# current status -> {new status: who may make that change}
TRANSITIONS = {
    PENDING: {SHORTLISTED: "CLIENT", ACCEPTED: "CLIENT", REJECTED: "CLIENT", WITHDRAWN: "FREELANCER"},
    SHORTLISTED: {ACCEPTED: "CLIENT", REJECTED: "CLIENT", WITHDRAWN: "FREELANCER"},
    ACCEPTED: {},
    REJECTED: {},
    WITHDRAWN: {},
}
CLIENT_TARGETS = (SHORTLISTED, ACCEPTED, REJECTED)   # the buttons a client sees, in display order
FINAL_STATUSES = tuple(s for s, nxt in TRANSITIONS.items() if not nxt)

# ---------------------------------------------------------------------------
# Input limits
# ---------------------------------------------------------------------------
PROPOSAL_MIN_LENGTH = 30
PROPOSAL_MAX_LENGTH = 5000
NOTE_MAX_LENGTH = 1000
MAX_RATE = 1_000_000
DURATION_UNITS = {"DAYS": 1, "WEEKS": 7, "MONTHS": 30}
DURATION_LABELS = {"DAYS": "day", "WEEKS": "week", "MONTHS": "month"}
MAX_DURATION_DAYS = 3650          # ten years


class ApplicationError(Exception):
    """Base class: `message` is safe to show to the user."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


class ProjectNotFoundError(ApplicationError):
    pass


class ProjectNotOpenError(ApplicationError):
    pass


class DuplicateApplicationError(ApplicationError):
    def __init__(self, message="You have already applied to this project.", application_id=None):
        super().__init__(message)
        self.application_id = application_id


class ApplicationNotFoundError(ApplicationError):
    pass


class ApplicationForbiddenError(ApplicationError):
    pass


class InvalidStatusTransitionError(ApplicationError):
    pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _oid(value):
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


def _now():
    return datetime.now(timezone.utc)


def normalize_status(value):
    """'shortlisted' -> 'SHORTLISTED'; anything that is not a real status -> None."""
    status = (value or "").strip().upper()
    return status if status in ALL_STATUSES else None


def can_transition(current, target, actor_role):
    """True only if `actor_role` ('CLIENT' / 'FREELANCER') may move `current` -> `target`."""
    allowed_role = TRANSITIONS.get(current, {}).get(target)
    return allowed_role is not None and allowed_role == actor_role


def allowed_client_actions(status):
    return [t for t in CLIENT_TARGETS if can_transition(status, t, "CLIENT")]


def freelancer_can_withdraw(status):
    return can_transition(status, WITHDRAWN, "FREELANCER")


# ---------------------------------------------------------------------------
# Schema / indexes (idempotent, additive, never drops anything)
# ---------------------------------------------------------------------------
_SCHEMA_READY = set()


def ensure_application_schema(db=None):
    """
    Make sure the `applications` collection can hold Phase 12 data:
      * its validator accepts WITHDRAWN (the Phase 1 validator did not know that status),
      * a unique (project_id, freelancer_id) index exists,
      * the lookup indexes exist.
    Safe to call repeatedly; runs once per database per process. Failures are logged, not fatal -
    the explicit duplicate check in create_application still protects the data.
    """
    db = db if db is not None else get_db()
    if db.name in _SCHEMA_READY:
        return
    try:
        if "applications" in db.list_collection_names():
            db.command("collMod", "applications", validator=APPLICATIONS_VALIDATOR, validationLevel="moderate")
        else:
            db.create_collection("applications", validator=APPLICATIONS_VALIDATOR)
    except PyMongoError as exc:
        logger.warning("Could not update the applications validator: %s", exc)

    coll = db.applications
    try:
        coll.create_index([("project_id", ASCENDING), ("freelancer_id", ASCENDING)],
                          unique=True, name="uniq_project_freelancer")
    except PyMongoError as exc:
        logger.warning("Could not create the unique application index (existing duplicates?): %s", exc)
    for field in ("status", "applied_at"):
        try:
            coll.create_index(field)
        except PyMongoError as exc:
            logger.warning("Could not create applications index on %s: %s", field, exc)
    _SCHEMA_READY.add(db.name)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_application_input(form):
    """
    Validate the apply form. Returns (errors, cleaned). `cleaned` holds the parsed values and is only
    meant to be used when `errors` is empty.
    """
    errors = []
    cleaned = {}

    proposal = (form.get("proposal") or "").strip()
    if not proposal:
        errors.append("A proposal is required.")
    elif len(proposal) < PROPOSAL_MIN_LENGTH:
        errors.append(f"Your proposal is too short - please write at least {PROPOSAL_MIN_LENGTH} characters.")
    elif len(proposal) > PROPOSAL_MAX_LENGTH:
        errors.append(f"Your proposal is too long - the limit is {PROPOSAL_MAX_LENGTH} characters.")
    cleaned["proposal"] = proposal

    rate_raw = (form.get("proposed_rate") or "").strip()
    if not rate_raw:
        errors.append("Please enter your proposed rate.")
    else:
        try:
            rate = float(rate_raw)
        except ValueError:
            rate = None
            errors.append("Proposed rate must be a number.")
        if rate is not None:
            if not math.isfinite(rate):
                errors.append("Proposed rate must be a number.")
            elif rate <= 0:
                errors.append("Proposed rate must be greater than zero.")
            elif rate > MAX_RATE:
                errors.append(f"Proposed rate cannot be more than {MAX_RATE:,}.")
            else:
                cleaned["proposed_rate"] = round(rate, 2)

    value_raw = (form.get("duration_value") or "").strip()
    unit = (form.get("duration_unit") or "").strip().upper()
    if not value_raw:
        errors.append("Please enter your estimated completion time.")
    else:
        try:
            value = int(value_raw)
        except ValueError:
            value = None
            errors.append("Estimated completion time must be a whole number.")
        if value is not None:
            if value <= 0:
                errors.append("Estimated completion time must be at least 1.")
            elif unit not in DURATION_UNITS:
                errors.append("Please choose days, weeks or months for the estimated completion time.")
            elif value * DURATION_UNITS[unit] > MAX_DURATION_DAYS:
                errors.append("Estimated completion time cannot be longer than 10 years.")
            else:
                cleaned["estimated_duration_value"] = value
                cleaned["estimated_duration_unit"] = unit
                cleaned["estimated_duration_days"] = value * DURATION_UNITS[unit]
    if value_raw and unit not in DURATION_UNITS and not any("choose days" in e for e in errors):
        errors.append("Please choose days, weeks or months for the estimated completion time.")

    return errors, cleaned


def validate_note(note):
    """The optional message a client attaches to a decision. Returns (errors, cleaned_note)."""
    note = (note or "").strip()
    if len(note) > NOTE_MAX_LENGTH:
        return [f"Your message is too long - the limit is {NOTE_MAX_LENGTH} characters."], note
    return [], note


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def _money(value):
    value = float(value)
    return f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"


def format_rate(doc):
    rate = doc.get("proposed_rate")
    if rate is None:
        return "Not provided"
    return f"${_money(rate)}/hr" if doc.get("rate_type") == "HOURLY" else f"${_money(rate)} fixed"


def format_duration(doc):
    value, unit = doc.get("estimated_duration_value"), doc.get("estimated_duration_unit")
    if not value or unit not in DURATION_LABELS:
        return "Not provided"
    return f"{value} {DURATION_LABELS[unit]}{'' if value == 1 else 's'}"


def _decorate(doc):
    """Add display-only fields. Returns the same dict."""
    status = doc.get("status")
    # Applications written before Phase 12 (e.g. Phase 10 fixtures) have no proposal / response text.
    doc["proposal"] = doc.get("proposal") or ""
    doc["client_response"] = doc.get("client_response") or ""
    doc["id"] = str(doc["_id"])
    doc["status_label"] = STATUS_LABELS.get(status, status or "Unknown")
    doc["rate_display"] = format_rate(doc)
    doc["duration_display"] = format_duration(doc)
    doc["client_actions"] = allowed_client_actions(status)
    doc["can_withdraw"] = freelancer_can_withdraw(status)
    doc["is_final"] = status in FINAL_STATUSES
    doc["history"] = _history_for_display(doc)
    return doc


def _history_for_display(doc):
    entries = doc.get("status_history")
    if not entries:      # an application written by an earlier phase / test has no history
        entries = [{"status": doc.get("status"), "changed_at": doc.get("applied_at") or doc.get("created_at"),
                    "changed_by_role": "FREELANCER", "note": ""}]
    shown = []
    for entry in entries:
        shown.append({
            "status": entry.get("status"),
            "status_label": STATUS_LABELS.get(entry.get("status"), entry.get("status")),
            "changed_at": entry.get("changed_at"),
            "by": {"FREELANCER": "Freelancer", "CLIENT": "Client"}.get(entry.get("changed_by_role"), "System"),
            "note": entry.get("note") or "",
        })
    return shown


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
def get_application_for(project_id, freelancer_user_id):
    """This freelancer's application for this project, or None."""
    pid, fid = _oid(project_id), _oid(freelancer_user_id)
    if pid is None or fid is None:
        return None
    return get_db().applications.find_one({"project_id": pid, "freelancer_id": fid})


def create_application(freelancer_user_id, project_id, cleaned):
    """
    Create a PENDING application. `freelancer_user_id` must be the logged-in user's id (route passes
    session["user_id"]). Raises ProjectNotFoundError, ProjectNotOpenError or DuplicateApplicationError.
    Returns the new application id (str).
    """
    db = get_db()
    ensure_application_schema(db)
    fid, pid = _oid(freelancer_user_id), _oid(project_id)
    if fid is None:
        raise ApplicationForbiddenError("Only freelancers can apply to projects.")
    project = db.projects.find_one({"_id": pid}) if pid is not None else None
    if project is None:
        raise ProjectNotFoundError("That project does not exist.")
    if project.get("status") != "OPEN":
        raise ProjectNotOpenError("This project is no longer open for applications.")

    existing = db.applications.find_one({"project_id": pid, "freelancer_id": fid}, {"_id": 1})
    if existing:
        raise DuplicateApplicationError(application_id=str(existing["_id"]))

    now = _now()
    doc = {
        "project_id": pid,
        "freelancer_id": fid,
        "project_title": project.get("title", ""),
        "proposal": cleaned["proposal"],
        "proposed_rate": cleaned["proposed_rate"],
        "rate_type": "HOURLY" if project.get("budget_type") == "HOURLY" else "FIXED",
        "estimated_duration_value": cleaned["estimated_duration_value"],
        "estimated_duration_unit": cleaned["estimated_duration_unit"],
        "estimated_duration_days": cleaned["estimated_duration_days"],
        "status": PENDING,
        "client_response": "",
        "status_history": [{"status": PENDING, "changed_at": now, "changed_by_role": "FREELANCER", "note": ""}],
        "applied_at": now,
        "created_at": now,
        "updated_at": now,
    }
    try:
        result = db.applications.insert_one(doc)
    except DuplicateKeyError:
        raise DuplicateApplicationError()
    doc["_id"] = result.inserted_id
    _phase22_hook("new", doc, project)          # notify the client (never breaks the application)
    return str(result.inserted_id)


# ---------------------------------------------------------------------------
# Status changes
# ---------------------------------------------------------------------------
def change_status(application_id, target_status, actor_user_id, actor_role, note=""):
    """
    Move an application to `target_status` on behalf of the logged-in user.

    CLIENT     must own the application's project; may shortlist / accept / reject.
    FREELANCER must own the application; may only withdraw.
    Anyone else (including ADMIN) is refused.

    Raises ApplicationNotFoundError, ApplicationForbiddenError or InvalidStatusTransitionError.
    Returns the updated application (decorated).
    """
    db = get_db()
    aid, uid = _oid(application_id), _oid(actor_user_id)
    application = db.applications.find_one({"_id": aid}) if aid is not None else None
    if application is None:
        raise ApplicationNotFoundError("That application does not exist.")
    if uid is None or actor_role not in ("CLIENT", "FREELANCER"):
        raise ApplicationForbiddenError("You are not allowed to change this application.")

    if actor_role == "FREELANCER":
        if application["freelancer_id"] != uid:
            raise ApplicationForbiddenError("You can only change your own applications.")
    else:
        project = db.projects.find_one({"_id": application.get("project_id")}, {"client_id": 1})
        if project is None or project.get("client_id") != uid:
            raise ApplicationForbiddenError("You can only manage applications for your own projects.")

    target = normalize_status(target_status)
    current = application.get("status")
    if target is None:
        raise InvalidStatusTransitionError("That is not a valid status.")
    # A status that belongs to the other role (a freelancer deciding, a client withdrawing) is a permission
    # problem, not merely a bad transition.
    if target != PENDING and actor_role != ("FREELANCER" if target == WITHDRAWN else "CLIENT"):
        raise ApplicationForbiddenError("You are not allowed to set that status.")
    if not can_transition(current, target, actor_role):
        if current in FINAL_STATUSES:
            raise InvalidStatusTransitionError(
                f"This application is already {STATUS_LABELS.get(current, current).lower()} and can no longer be changed.")
        raise InvalidStatusTransitionError(
            f"An application that is {STATUS_LABELS.get(current, current).lower()} cannot be set to "
            f"{STATUS_LABELS[target].lower()} by you.")

    note = (note or "").strip()[:NOTE_MAX_LENGTH]
    now = _now()
    update = {
        "$set": {"status": target, "updated_at": now},
        "$push": {"status_history": {"status": target, "changed_at": now, "changed_by_role": actor_role, "note": note}},
    }
    if actor_role == "CLIENT" and note:
        update["$set"]["client_response"] = note

    # Conditional on the status we just validated against: if it changed meanwhile, nothing is written.
    result = db.applications.update_one({"_id": aid, "status": current}, update)
    if result.matched_count == 0:
        raise InvalidStatusTransitionError("This application was just changed by someone else. Please reload the page.")
    updated = db.applications.find_one({"_id": aid})
    if target in (SHORTLISTED, ACCEPTED, REJECTED):
        # Phase 22: notify the freelancer; ACCEPTED also creates the contract and starts the project
        _phase22_hook("status", updated, db.projects.find_one({"_id": updated.get("project_id")}), target)
    return _decorate(updated)


def _phase22_hook(kind, application, project, target=None):
    """Lazy, failure-proof call into services.workspace_service (contracts and notifications)."""
    if project is None:
        return
    try:
        from services import workspace_service
    except ImportError:
        return
    try:
        if kind == "new":
            workspace_service.on_new_application(application, project)
        else:
            workspace_service.on_application_status(application, target, project)
    except Exception:
        logger.exception("Phase 22 application hook failed")


def withdraw_application(application_id, freelancer_user_id, note=""):
    return change_status(application_id, WITHDRAWN, freelancer_user_id, "FREELANCER", note)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def get_application(application_id):
    """The raw application document, or None (also None for a malformed id)."""
    aid = _oid(application_id)
    if aid is None:
        return None
    return get_db().applications.find_one({"_id": aid})


def project_owner_id(application):
    """The user id (ObjectId) of the client who owns this application's project, or None if the project is gone."""
    project = get_db().projects.find_one({"_id": application.get("project_id")}, {"client_id": 1})
    return project.get("client_id") if project else None


def user_can_view(application, user_id, role):
    """
    Who may read an application: the freelancer who sent it, the client who owns the project, or an admin.
    """
    uid = _oid(user_id)
    if uid is None:
        return False
    if role == "ADMIN":
        return True
    if role == "FREELANCER":
        return application.get("freelancer_id") == uid
    if role == "CLIENT":
        return project_owner_id(application) == uid
    return False


def get_application_detail(application_id):
    """
    The application plus the project summary and (public-safe) freelancer profile for the detail page.
    Returns None if it does not exist.
    """
    doc = get_application(application_id)
    if doc is None:
        return None
    db = get_db()
    _decorate(doc)
    project = db.projects.find_one({"_id": doc.get("project_id")})
    doc["project"] = project
    doc["project_missing"] = project is None
    doc["project_title_display"] = (project or {}).get("title") or doc.get("project_title") or "Project no longer available"
    doc["freelancer"] = get_public_freelancer_profile(str(doc["freelancer_id"]))
    return doc


def _enrich(docs, with_project=True, with_freelancer=True):
    """Attach project and freelancer info to a page of applications using two batched queries."""
    db = get_db()
    projects, freelancers = {}, {}
    if with_project and docs:
        ids = list({d["project_id"] for d in docs if d.get("project_id")})
        projects = {p["_id"]: p for p in db.projects.find(
            {"_id": {"$in": ids}}, {"title": 1, "status": 1, "budget": 1, "budget_type": 1})}
    if with_freelancer and docs:
        ids = list({d["freelancer_id"] for d in docs})
        names = {u["_id"]: u.get("name") for u in db.users.find({"_id": {"$in": ids}}, {"name": 1})}
        profiles = {f["user_id"]: f for f in db.freelancers.find(
            {"user_id": {"$in": ids}}, {"user_id": 1, "professional_title": 1, "skills": 1, "experience_years": 1,
                                         "hourly_rate": 1, "location": 1})}
        for uid in ids:
            profile = profiles.get(uid, {})
            freelancers[uid] = {"user_id": str(uid), "name": names.get(uid) or "Unknown freelancer",
                                "professional_title": profile.get("professional_title"),
                                "skills": profile.get("skills") or [],
                                "experience_years": profile.get("experience_years"),
                                "hourly_rate": profile.get("hourly_rate"), "location": profile.get("location")}
    for d in docs:
        _decorate(d)
        project = projects.get(d.get("project_id"))
        d["project"] = project
        d["project_title_display"] = (project or {}).get("title") or d.get("project_title") or "Project no longer available"
        d["freelancer"] = freelancers.get(d["freelancer_id"])
    return docs


def _page(query, page, per_page, **enrich):
    db = get_db()
    total = db.applications.count_documents(query)
    skip = max(page - 1, 0) * per_page
    docs = list(db.applications.find(query).sort([("applied_at", DESCENDING), ("_id", DESCENDING)])
                .skip(skip).limit(per_page))
    return _enrich(docs, **enrich), total


def list_for_freelancer(freelancer_user_id, status=None, page=1, per_page=10):
    """The logged-in freelancer's own applications (newest first) and the total count."""
    fid = _oid(freelancer_user_id)
    if fid is None:
        return [], 0
    query = {"freelancer_id": fid}
    if normalize_status(status):
        query["status"] = normalize_status(status)
    return _page(query, page, per_page, with_freelancer=False)


def _owned_project_ids(client_user_id):
    cid = _oid(client_user_id)
    if cid is None:
        return []
    return [p["_id"] for p in get_db().projects.find({"client_id": cid}, {"_id": 1})]


def list_for_client(client_user_id, status=None, project_id=None, page=1, per_page=10):
    """
    Applications received on projects owned by this client. `project_id` narrows to one project, but
    only if the client owns it - otherwise the result is empty (never someone else's applications).
    """
    owned = _owned_project_ids(client_user_id)
    if project_id:
        pid = _oid(project_id)
        owned = [pid] if pid in owned else []
    if not owned:
        return [], 0
    query = {"project_id": {"$in": owned}}
    if normalize_status(status):
        query["status"] = normalize_status(status)
    return _page(query, page, per_page)


def list_for_project(project_id, status=None, page=1, per_page=10):
    """
    Applications for ONE project, no ownership check. Callers (admin or the owner, already verified in
    the route) are responsible for authorisation.
    """
    pid = _oid(project_id)
    if pid is None:
        return [], 0
    query = {"project_id": pid}
    if normalize_status(status):
        query["status"] = normalize_status(status)
    return _page(query, page, per_page)


def status_counts(query):
    """{status: n} for every status (zeros included) plus 'ALL'."""
    counts = {s: 0 for s in ALL_STATUSES}
    for row in get_db().applications.aggregate([{"$match": query}, {"$group": {"_id": "$status", "n": {"$sum": 1}}}]):
        if row["_id"] in counts:
            counts[row["_id"]] = row["n"]
    counts["ALL"] = sum(counts[s] for s in ALL_STATUSES)
    return counts


def counts_for_freelancer(freelancer_user_id):
    fid = _oid(freelancer_user_id)
    return status_counts({"freelancer_id": fid}) if fid is not None else status_counts({"_id": None})


def counts_for_client(client_user_id, project_id=None):
    owned = _owned_project_ids(client_user_id)
    if project_id:
        pid = _oid(project_id)
        owned = [pid] if pid in owned else []
    return status_counts({"project_id": {"$in": owned}})


def counts_for_project(project_id):
    pid = _oid(project_id)
    return status_counts({"project_id": pid}) if pid is not None else status_counts({"_id": None})


def application_counts_by_project(client_user_id):
    """{project_id (str): {"total": n, "pending": n}} for every project this client owns that has applications."""
    owned = _owned_project_ids(client_user_id)
    if not owned:
        return {}
    out = {}
    pipeline = [{"$match": {"project_id": {"$in": owned}}},
                {"$group": {"_id": {"p": "$project_id", "s": "$status"}, "n": {"$sum": 1}}}]
    for row in get_db().applications.aggregate(pipeline):
        entry = out.setdefault(str(row["_id"]["p"]), {"total": 0, "pending": 0})
        entry["total"] += row["n"]
        if row["_id"]["s"] == PENDING:
            entry["pending"] += row["n"]
    return out
