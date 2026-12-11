"""
Project & milestone management (Phase 22). Business rules live here; routes/workspace.py only parses requests.

Collections: project_contracts (one per project, unique project_id), milestones, tasks, user_activity (timeline).

CONTRACT (project_contracts): project_id, application_id, client_id, freelancer_id, title, terms, agreed_amount,
rate_type, currency, start_date, end_date ("YYYY-MM-DD" or ""), status, agreement_accepted_by_freelancer (+_at),
cancellation_reason / cancelled_by / cancelled_at, completed_at, created_at, updated_at.
Created exactly once (idempotent, unique project_id) when an application becomes ACCEPTED. The project's status
mirrors the contract's status.

STATUS TABLES (details in docs/PHASE_21_22.md)
  contract / project   IN_PROGRESS -> UNDER_REVIEW   automatic, when the contract has >= 1 milestone and ALL are APPROVED
                       UNDER_REVIEW -> IN_PROGRESS   automatic, when a milestone is added or sent back for revision
                       IN_PROGRESS|UNDER_REVIEW -> COMPLETED   client confirms (IN_PROGRESS only if there are no milestones)
                       IN_PROGRESS|UNDER_REVIEW -> CANCELLED   either party, reason required
                       COMPLETED, CANCELLED are final
  milestone            freelancer: PENDING|IN_PROGRESS|REVISION_REQUIRED -> SUBMITTED (agreement must be confirmed; note
                         required, file optional), PENDING|REVISION_REQUIRED -> IN_PROGRESS
                       client: SUBMITTED -> APPROVED | REVISION_REQUIRED (feedback required)
                       Every change is a conditional update on the status that was validated, so concurrent requests
                       cannot both succeed.
  task                 TODO / IN_PROGRESS / DONE, any participant may move a card to any column.

PROGRESS %: with milestones = round(100 * APPROVED / all milestones); without milestones = round(100 * DONE /
all tasks); with neither = 0; a COMPLETED contract is always 100.
Overdue: a milestone/task with a due date before today (UTC) that is not APPROVED/DONE while the contract is active.

ACCESS: only the contract's client and freelancer may mutate; an ADMIN may read. Others 403, unknown project 404.
Child ids (milestone/task) are always queried together with the project id so an id from another project is a 404.
"""

import logging
from datetime import date, datetime, timedelta, timezone

from pymongo.errors import DuplicateKeyError

from utils.audit import log_activity
from utils.common import aware, clean_str, clean_text, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

ACTIVE = ("IN_PROGRESS", "UNDER_REVIEW")
FINAL = ("COMPLETED", "CANCELLED")
MILESTONE_EDITABLE = ("PENDING", "IN_PROGRESS", "REVISION_REQUIRED")
# (role, action) -> (allowed current statuses, new status)
MILESTONE_TRANSITIONS = {
    ("FREELANCER", "start"): (("PENDING", "REVISION_REQUIRED"), "IN_PROGRESS"),
    ("FREELANCER", "submit"): (("PENDING", "IN_PROGRESS", "REVISION_REQUIRED"), "SUBMITTED"),
    ("CLIENT", "approve"): (("SUBMITTED",), "APPROVED"),
    ("CLIENT", "revise"): (("SUBMITTED",), "REVISION_REQUIRED"),
}
MILESTONE_ACTIVITY = {"start": "milestone_started", "submit": "milestone_submitted",
                      "approve": "milestone_approved", "revise": "milestone_revision_requested"}
ACTION_LABELS = {
    "contract_created": "Contract created", "agreement_accepted": "Work agreement confirmed",
    "milestone_created": "Milestone added", "milestone_updated": "Milestone edited",
    "milestone_deleted": "Milestone deleted", "milestone_started": "Milestone started",
    "milestone_submitted": "Work submitted", "milestone_approved": "Milestone approved",
    "milestone_revision_requested": "Revision requested", "task_created": "Task added", "task_updated": "Task edited",
    "task_deleted": "Task deleted", "task_moved": "Task moved", "project_under_review": "All milestones approved",
    "project_completed": "Project completed", "project_cancelled": "Project cancelled",
}
MAX_MILESTONES = 50
MAX_TASKS = 200


class WorkspaceError(Exception):
    """`message` is safe to show; `status` is the HTTP status the route should answer (400/403/404/409)."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


# ------------------------------------------------------------------ helpers
def _today():
    return datetime.now(timezone.utc).date()


def parse_date(value, label="Date"):
    """'YYYY-MM-DD' -> same string; '' -> ''; anything else raises WorkspaceError."""
    value = clean_str(value, 10)
    if not value:
        return ""
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise WorkspaceError(f"{label} must be a valid date (YYYY-MM-DD).")
    return value


def _is_overdue(due, done):
    if done or not due:
        return False
    try:
        return datetime.strptime(due, "%Y-%m-%d").date() < _today()
    except ValueError:
        return False


def _page_link(project_id):
    return f"/workspace/{project_id}"


def _notify(user_id, ntype, title, body, project_id):
    try:
        from services.notification_service import notify
        notify(user_id, ntype, title, body, _page_link(project_id))
    except Exception:
        logger.exception("Notification failed")


def _other_party(contract, user_id):
    uid = to_oid(user_id)
    return contract["freelancer_id"] if uid == contract["client_id"] else contract["client_id"]


def _name(user_id):
    user = get_db().users.find_one({"_id": user_id}, {"name": 1}) or {}
    return user.get("name") or "Someone"


def viewer_role(contract, user_id, session_role=None):
    uid = to_oid(user_id)
    if uid is not None and uid == contract.get("client_id"):
        return "CLIENT"
    if uid is not None and uid == contract.get("freelancer_id"):
        return "FREELANCER"
    if session_role == "ADMIN":
        return "ADMIN"
    return None


def get_contract_for(project_id, user_id, session_role=None, write=False):
    """
    (contract, role) for a participant (or admin for reading). 404 unknown project/contract, 403 outsiders and admins
    asking for write access.
    """
    pid = to_oid(project_id)
    contract = get_db().project_contracts.find_one({"project_id": pid}) if pid else None
    if contract is None:
        raise WorkspaceError("Workspace not found.", 404)
    role = viewer_role(contract, user_id, session_role)
    if role is None or (write and role == "ADMIN"):
        raise WorkspaceError("You do not have access to this workspace.", 403)
    return contract, role


def _require_active(contract):
    fresh = get_db().project_contracts.find_one({"_id": contract["_id"]}) or contract
    if fresh["status"] not in ACTIVE:
        raise WorkspaceError("This project is " + fresh["status"].replace("_", " ").lower() + "; it can no longer be changed.")
    return fresh


def _log(user_id, action, project_id, entity_type=None, entity_id=None, meta=None):
    log_activity(user_id, action, entity_type, entity_id, project_id, meta)


def _set_project_status(project_id, status):
    get_db().projects.update_one({"_id": project_id}, {"$set": {"status": status, "updated_at": utcnow()}})


# ------------------------------------------------------------------ application hooks
def on_new_application(application, project):
    """Tell the client who owns the project that someone applied (type "application")."""
    try:
        who = _name(application["freelancer_id"])
        from services.notification_service import notify
        notify(project["client_id"], "application", f"New application from {who}",
               f"For: {project.get('title', 'your project')}", f"/applications/project/{project['_id']}")
    except Exception:
        logger.exception("on_new_application failed")


def on_application_status(application, new_status, project):
    """After a status change: notify the freelancer; on ACCEPTED also create the contract and send "hired"."""
    try:
        from services.notification_service import notify
        title = (project or {}).get("title") or application.get("project_title") or "your application"
        link = f"/applications/{application['_id']}"
        labels = {"SHORTLISTED": "shortlisted", "REJECTED": "not selected", "ACCEPTED": "accepted"}
        if new_status in labels:
            notify(application["freelancer_id"], "application", f"Your application was {labels[new_status]}",
                   f"Project: {title}", link)
        if new_status == "ACCEPTED" and project:
            contract, created = create_contract_for_application(application, project)
            if created and contract["freelancer_id"] == application["freelancer_id"]:
                notify(application["freelancer_id"], "hired", f"You were hired for {title}",
                       "Open the workspace and confirm the work agreement to get started.", _page_link(project["_id"]))
    except Exception:
        logger.exception("on_application_status failed")


# ------------------------------------------------------------------ contract
def create_contract_for_application(application, project):
    """Idempotent. Returns (contract, created). The project becomes IN_PROGRESS."""
    from config import Config
    db = get_db()
    existing = db.project_contracts.find_one({"project_id": project["_id"]})
    if existing:
        return existing, False
    now = utcnow()
    start = now.date()
    end = (project.get("deadline") or "")[:10]
    days = application.get("estimated_duration_days")
    if not end and isinstance(days, (int, float)) and days > 0:
        end = (start + timedelta(days=int(days))).isoformat()
    note = clean_text(application.get("client_response") or "", 1000)
    doc = {
        "project_id": project["_id"], "application_id": application["_id"],
        "client_id": project["client_id"], "freelancer_id": application["freelancer_id"],
        "title": project.get("title") or application.get("project_title") or "Project",
        "terms": note or "Scope and deliverables as described in the project post and the accepted proposal.",
        "agreed_amount": application.get("proposed_rate"),
        "rate_type": application.get("rate_type") or project.get("budget_type") or "FIXED",
        "currency": project.get("currency") or Config.DEFAULT_CURRENCY,
        "start_date": start.isoformat(), "end_date": end,
        "status": "IN_PROGRESS",
        "agreement_accepted_by_freelancer": False, "agreement_accepted_at": None,
        "created_at": now, "updated_at": now,
    }
    try:
        doc["_id"] = db.project_contracts.insert_one(doc).inserted_id
    except DuplicateKeyError:
        return db.project_contracts.find_one({"project_id": project["_id"]}), False
    if db.project_contracts.count_documents({"project_id": project["_id"]}) > 1:      # no unique index: keep the oldest
        first = db.project_contracts.find_one({"project_id": project["_id"]}, sort=[("_id", 1)])
        if first["_id"] != doc["_id"]:
            db.project_contracts.delete_one({"_id": doc["_id"]})
            return first, False
    _set_project_status(project["_id"], "IN_PROGRESS")
    _log(project["client_id"], "contract_created", project["_id"], "contract", doc["_id"])
    return doc, True


def accept_agreement(project_id, user_id, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    if role != "FREELANCER":
        raise WorkspaceError("Only the freelancer confirms the work agreement.", 403)
    contract = _require_active(contract)
    if contract.get("agreement_accepted_by_freelancer"):
        return contract
    now = utcnow()
    result = get_db().project_contracts.update_one(
        {"_id": contract["_id"], "agreement_accepted_by_freelancer": {"$ne": True}},
        {"$set": {"agreement_accepted_by_freelancer": True, "agreement_accepted_at": now, "updated_at": now}})
    if result.matched_count:
        _log(user_id, "agreement_accepted", contract["project_id"], "contract", contract["_id"])
        _notify(contract["client_id"], "system", f"{_name(to_oid(user_id))} confirmed the work agreement",
                contract["title"], contract["project_id"])
    return get_db().project_contracts.find_one({"_id": contract["_id"]})


def sync_status(project_id):
    """Move the contract between IN_PROGRESS and UNDER_REVIEW according to the milestones (see module doc)."""
    db = get_db()
    contract = db.project_contracts.find_one({"project_id": project_id})
    if contract is None or contract["status"] not in ACTIVE:
        return contract
    states = [m["status"] for m in db.milestones.find({"project_id": project_id}, {"status": 1})]
    target = "UNDER_REVIEW" if states and all(s == "APPROVED" for s in states) else "IN_PROGRESS"
    if target != contract["status"]:
        result = db.project_contracts.update_one({"_id": contract["_id"], "status": contract["status"]},
                                                 {"$set": {"status": target, "updated_at": utcnow()}})
        if result.matched_count:
            _set_project_status(project_id, target)
            if target == "UNDER_REVIEW":
                _log(contract["freelancer_id"], "project_under_review", project_id)
                _notify(contract["client_id"], "system", "All milestones approved",
                        f"{contract['title']}: confirm completion when you are ready.", project_id)
    return db.project_contracts.find_one({"_id": contract["_id"]})


def complete_project(project_id, user_id, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    if role != "CLIENT":
        raise WorkspaceError("Only the client can confirm that the project is complete.", 403)
    db = get_db()
    contract = sync_status(contract["project_id"])
    if contract["status"] == "COMPLETED":
        raise WorkspaceError("This project is already completed.")
    if contract["status"] == "CANCELLED":
        raise WorkspaceError("A cancelled project cannot be completed.")
    has_milestones = db.milestones.count_documents({"project_id": contract["project_id"]}) > 0
    if contract["status"] != "UNDER_REVIEW" and has_milestones:
        raise WorkspaceError("Approve every milestone before confirming completion.")
    now = utcnow()
    result = db.project_contracts.update_one(
        {"_id": contract["_id"], "status": {"$in": list(ACTIVE)}},
        {"$set": {"status": "COMPLETED", "completed_at": now, "updated_at": now}})
    if result.matched_count != 1:
        raise WorkspaceError("This project was just changed. Please reload.", 409)
    # exactly-once counters: only the request that won the conditional update gets here
    _set_project_status(contract["project_id"], "COMPLETED")
    db.freelancers.update_one({"user_id": contract["freelancer_id"]}, {"$inc": {"completed_projects": 1}})
    db.clients.update_one({"user_id": contract["client_id"]}, {"$inc": {"total_projects": 1}})
    _log(user_id, "project_completed", contract["project_id"])
    _notify(contract["freelancer_id"], "system", "Project completed",
            f"{contract['title']} was marked complete. You can now leave a review.", contract["project_id"])
    return db.project_contracts.find_one({"_id": contract["_id"]})


def cancel_project(project_id, user_id, reason, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    reason = clean_text(reason, 500)
    if len(reason) < 5:
        raise WorkspaceError("Please give a reason (at least 5 characters).")
    now = utcnow()
    result = get_db().project_contracts.update_one(
        {"_id": contract["_id"], "status": {"$in": list(ACTIVE)}},
        {"$set": {"status": "CANCELLED", "cancellation_reason": reason, "cancelled_by": to_oid(user_id),
                  "cancelled_at": now, "updated_at": now}})
    if result.matched_count != 1:
        raise WorkspaceError("Only a project that is in progress or under review can be cancelled.")
    _set_project_status(contract["project_id"], "CANCELLED")
    _log(user_id, "project_cancelled", contract["project_id"], meta={"by": role})
    _notify(_other_party(contract, user_id), "system", "Project cancelled",
            f"{contract['title']} was cancelled by the {role.lower()}: {reason[:200]}", contract["project_id"])
    return get_db().project_contracts.find_one({"_id": contract["_id"]})


# ------------------------------------------------------------------ milestones
def _milestone(contract, milestone_id):
    mid = to_oid(milestone_id)
    row = get_db().milestones.find_one({"_id": mid, "project_id": contract["project_id"]}) if mid else None
    if row is None:
        raise WorkspaceError("Milestone not found.", 404)
    return row


def _clean_milestone(form):
    title = clean_str(form.get("title"), 120)
    if not title:
        raise WorkspaceError("A milestone needs a title.")
    amount = form.get("amount")
    value = None
    if isinstance(amount, str) and amount.strip():
        try:
            value = float(amount.strip())
        except ValueError:
            raise WorkspaceError("Amount must be a number.")
        if value != value or value < 0 or value > 100_000_000:
            raise WorkspaceError("Amount must be between 0 and 100,000,000.")
    return {"title": title, "description": clean_text(form.get("description"), 1000), "amount": value,
            "due_date": parse_date(form.get("due_date"), "Due date")}


def create_milestone(project_id, user_id, form, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    if role != "CLIENT":
        raise WorkspaceError("Only the client can add milestones.", 403)
    contract = _require_active(contract)
    db = get_db()
    if db.milestones.count_documents({"project_id": contract["project_id"]}) >= MAX_MILESTONES:
        raise WorkspaceError(f"A project can have at most {MAX_MILESTONES} milestones.")
    data = _clean_milestone(form)
    last = db.milestones.find_one({"project_id": contract["project_id"]}, sort=[("order", -1)])
    order = (last.get("order", 0) if last else 0) + 1
    requested = form.get("order")
    if isinstance(requested, str) and requested.strip().isdigit():
        order = max(1, min(int(requested), 999))
    now = utcnow()
    doc = dict(data, project_id=contract["project_id"], status="PENDING", order=order, submissions=[],
               feedback="", created_by=to_oid(user_id), created_at=now, updated_at=now)
    mid = db.milestones.insert_one(doc).inserted_id
    _log(user_id, "milestone_created", contract["project_id"], "milestone", mid, {"title": data["title"]})
    _notify(contract["freelancer_id"], "milestone", "New milestone added", data["title"], contract["project_id"])
    sync_status(contract["project_id"])
    return mid


def update_milestone(project_id, milestone_id, user_id, form, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    if role != "CLIENT":
        raise WorkspaceError("Only the client can edit milestones.", 403)
    contract = _require_active(contract)
    milestone = _milestone(contract, milestone_id)
    if milestone["status"] not in MILESTONE_EDITABLE:
        raise WorkspaceError("A submitted or approved milestone can no longer be edited.")
    data = _clean_milestone(form)
    requested = form.get("order")
    if isinstance(requested, str) and requested.strip().isdigit():
        data["order"] = max(1, min(int(requested), 999))
    data["updated_at"] = utcnow()
    result = get_db().milestones.update_one(
        {"_id": milestone["_id"], "project_id": contract["project_id"], "status": milestone["status"]}, {"$set": data})
    if not result.matched_count:
        raise WorkspaceError("This milestone was just changed. Please reload.", 409)
    _log(user_id, "milestone_updated", contract["project_id"], "milestone", milestone["_id"])
    _notify(contract["freelancer_id"], "milestone", "A milestone was updated", data["title"], contract["project_id"])
    return True


def delete_milestone(project_id, milestone_id, user_id, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    if role != "CLIENT":
        raise WorkspaceError("Only the client can delete milestones.", 403)
    contract = _require_active(contract)
    milestone = _milestone(contract, milestone_id)
    if milestone["status"] != "PENDING":
        raise WorkspaceError("Only a milestone that has not been started can be deleted.")
    get_db().milestones.delete_one({"_id": milestone["_id"], "project_id": contract["project_id"], "status": "PENDING"})
    _log(user_id, "milestone_deleted", contract["project_id"], "milestone", milestone["_id"], {"title": milestone["title"]})
    _notify(contract["freelancer_id"], "milestone", "A milestone was removed", milestone["title"], contract["project_id"])
    sync_status(contract["project_id"])
    return True


def act_on_milestone(project_id, milestone_id, user_id, action, note="", file_doc=None, session_role=None):
    """start / submit (freelancer) and approve / revise (client). See MILESTONE_TRANSITIONS."""
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    transition = MILESTONE_TRANSITIONS.get((role, action))
    if transition is None:
        if action in {a for (_, a) in MILESTONE_TRANSITIONS}:
            raise WorkspaceError("Your role is not allowed to do that.", 403)
        raise WorkspaceError("Unknown action.")
    contract = _require_active(contract)
    milestone = _milestone(contract, milestone_id)
    allowed_from, new_status = transition
    if milestone["status"] not in allowed_from:
        raise WorkspaceError(f"A milestone that is {milestone['status'].replace('_', ' ').lower()} cannot be "
                             f"{'submitted' if action == 'submit' else 'moved that way'}.")
    note = clean_text(note, 1000)
    update = {"status": new_status, "updated_at": utcnow()}
    push = None
    if action == "submit":
        if not contract.get("agreement_accepted_by_freelancer"):
            raise WorkspaceError("Confirm the work agreement before submitting work.", 403)
        if not note:
            raise WorkspaceError("Add a short note describing what you are submitting.")
        push = {"at": utcnow(), "note": note, "file_id": file_doc["_id"] if file_doc else None,
                "file_name": file_doc["original_name"] if file_doc else None}
    if action == "revise":
        if not note:
            raise WorkspaceError("Please explain what needs to change.")
        update["feedback"] = note
    if action == "approve":
        update["feedback"] = note
        update["approved_at"] = utcnow()
    mutation = {"$set": update}
    if push:
        mutation["$push"] = {"submissions": push}
    result = get_db().milestones.update_one(
        {"_id": milestone["_id"], "project_id": contract["project_id"], "status": milestone["status"]}, mutation)
    if not result.matched_count:
        raise WorkspaceError("This milestone was just changed. Please reload.", 409)
    _log(user_id, MILESTONE_ACTIVITY[action], contract["project_id"], "milestone", milestone["_id"],
         {"title": milestone["title"]})
    verbs = {"start": "started", "submit": "submitted work for", "approve": "approved", "revise": "asked for changes on"}
    _notify(_other_party(contract, user_id), "milestone", f"{_name(to_oid(user_id))} {verbs[action]} a milestone",
            milestone["title"], contract["project_id"])
    sync_status(contract["project_id"])
    return new_status


# ------------------------------------------------------------------ tasks
def _task(contract, task_id):
    tid = to_oid(task_id)
    row = get_db().tasks.find_one({"_id": tid, "project_id": contract["project_id"]}) if tid else None
    if row is None:
        raise WorkspaceError("Task not found.", 404)
    return row


def _clean_task(contract, form):
    title = clean_str(form.get("title"), 120)
    if not title:
        raise WorkspaceError("A task needs a title.")
    assignee = None
    raw = clean_str(form.get("assignee"), 24)
    if raw in ("client", "freelancer"):
        assignee = contract[raw + "_id"]
    elif raw:
        candidate = to_oid(raw)
        if candidate not in (contract["client_id"], contract["freelancer_id"]):
            raise WorkspaceError("Tasks can only be assigned to the client or the freelancer of this project.")
        assignee = candidate
    deadline = parse_date(form.get("deadline"), "Deadline")
    # `due_date` mirrors `deadline` so the Phase 20 deadline reminders (which read due_date) cover tasks too
    return {"title": title, "description": clean_text(form.get("description"), 1000), "assignee_id": assignee,
            "deadline": deadline, "due_date": deadline}


def create_task(project_id, user_id, form, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    contract = _require_active(contract)
    db = get_db()
    if db.tasks.count_documents({"project_id": contract["project_id"]}) >= MAX_TASKS:
        raise WorkspaceError(f"A project can have at most {MAX_TASKS} tasks.")
    data = _clean_task(contract, form)
    now = utcnow()
    doc = dict(data, project_id=contract["project_id"], status="TODO", created_by=to_oid(user_id),
               created_at=now, updated_at=now)
    tid = db.tasks.insert_one(doc).inserted_id
    _log(user_id, "task_created", contract["project_id"], "task", tid, {"title": data["title"]})
    return tid


def update_task(project_id, task_id, user_id, form, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    contract = _require_active(contract)
    task = _task(contract, task_id)
    data = _clean_task(contract, form)
    data["updated_at"] = utcnow()
    get_db().tasks.update_one({"_id": task["_id"], "project_id": contract["project_id"]}, {"$set": data})
    _log(user_id, "task_updated", contract["project_id"], "task", task["_id"])
    return True


def delete_task(project_id, task_id, user_id, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    contract = _require_active(contract)
    task = _task(contract, task_id)
    get_db().tasks.delete_one({"_id": task["_id"], "project_id": contract["project_id"]})
    _log(user_id, "task_deleted", contract["project_id"], "task", task["_id"], {"title": task["title"]})
    return True


def move_task(project_id, task_id, user_id, status, session_role=None):
    contract, role = get_contract_for(project_id, user_id, session_role, write=True)
    status = clean_str(status, 20)
    if status not in ("TODO", "IN_PROGRESS", "DONE"):
        raise WorkspaceError("Unknown column.")
    contract = _require_active(contract)
    task = _task(contract, task_id)
    if task["status"] != status:
        get_db().tasks.update_one({"_id": task["_id"], "project_id": contract["project_id"]},
                                  {"$set": {"status": status, "updated_at": utcnow()}})
        _log(user_id, "task_moved", contract["project_id"], "task", task["_id"],
             {"title": task["title"], "from": task["status"], "to": status})
    return status


# ------------------------------------------------------------------ read models
def progress_percent(contract, milestones, tasks):
    if contract.get("status") == "COMPLETED":
        return 100
    if milestones:
        return round(100 * sum(1 for m in milestones if m["status"] == "APPROVED") / len(milestones))
    if tasks:
        return round(100 * sum(1 for t in tasks if t["status"] == "DONE") / len(tasks))
    return 0


def build_workspace(contract, viewer):
    """Everything the workspace page shows (milestones with flags, tasks by column, timeline, people, progress)."""
    db = get_db()
    pid = contract["project_id"]
    active = contract["status"] in ACTIVE
    milestones = list(db.milestones.find({"project_id": pid}).sort([("order", 1), ("created_at", 1)]))
    tasks = list(db.tasks.find({"project_id": pid}).sort("created_at", 1))
    people = {u["_id"]: u.get("name") for u in db.users.find(
        {"_id": {"$in": [contract["client_id"], contract["freelancer_id"]]}}, {"name": 1})}
    for m in milestones:
        m["overdue"] = active and _is_overdue(m.get("due_date"), m["status"] == "APPROVED")
        m["can_edit"] = viewer == "CLIENT" and active and m["status"] in MILESTONE_EDITABLE
        m["can_delete"] = viewer == "CLIENT" and active and m["status"] == "PENDING"
        m["can_start"] = viewer == "FREELANCER" and active and m["status"] in ("PENDING", "REVISION_REQUIRED")
        m["can_submit"] = viewer == "FREELANCER" and active and m["status"] in ("PENDING", "IN_PROGRESS", "REVISION_REQUIRED")
        m["can_review"] = viewer == "CLIENT" and active and m["status"] == "SUBMITTED"
    columns = {"TODO": [], "IN_PROGRESS": [], "DONE": []}
    for t in tasks:
        t["overdue"] = active and _is_overdue(t.get("deadline"), t["status"] == "DONE")
        t["assignee_name"] = people.get(t.get("assignee_id")) if t.get("assignee_id") else None
        columns.setdefault(t["status"], []).append(t)
    activity = list(db.user_activity.find({"project_id": pid}).sort("created_at", -1).limit(40))
    actors = {u["_id"]: u.get("name") for u in db.users.find(
        {"_id": {"$in": [a["user_id"] for a in activity if a.get("user_id")]}}, {"name": 1})}
    for a in activity:
        a["label"] = ACTION_LABELS.get(a["action"], a["action"].replace("_", " ").capitalize())
        a["actor"] = actors.get(a.get("user_id")) or "System"
        a["detail"] = (a.get("meta") or {}).get("title") or ""
        a["at"] = aware(a["created_at"])
    return {
        "contract": contract, "viewer": viewer, "active": active, "milestones": milestones, "columns": columns,
        "tasks": tasks, "activity": activity, "client_name": people.get(contract["client_id"]) or "Client",
        "freelancer_name": people.get(contract["freelancer_id"]) or "Freelancer",
        "progress": progress_percent(contract, milestones, tasks),
        "overdue_count": sum(1 for m in milestones if m["overdue"]) + sum(1 for t in tasks if t["overdue"]),
        "can_complete": viewer == "CLIENT" and (contract["status"] == "UNDER_REVIEW" or (
            contract["status"] == "IN_PROGRESS" and not milestones)),
        "can_cancel": viewer in ("CLIENT", "FREELANCER") and active,
        "needs_agreement": viewer == "FREELANCER" and active and not contract.get("agreement_accepted_by_freelancer"),
        "project_id": str(pid),
    }


def list_contracts(user_id, role, status=None, limit=100):
    db = get_db()
    uid = to_oid(user_id)
    query = {}
    if role == "CLIENT":
        query["client_id"] = uid
    elif role == "FREELANCER":
        query["freelancer_id"] = uid
    elif role != "ADMIN":
        return []
    if status in ("IN_PROGRESS", "UNDER_REVIEW", "COMPLETED", "CANCELLED"):
        query["status"] = status
    rows = list(db.project_contracts.find(query).sort("updated_at", -1).limit(limit))
    for c in rows:
        ms = list(db.milestones.find({"project_id": c["project_id"]}, {"status": 1, "due_date": 1}))
        ts = list(db.tasks.find({"project_id": c["project_id"]}, {"status": 1, "deadline": 1}))
        c["progress"] = progress_percent(c, ms, ts)
        c["overdue_count"] = (sum(1 for m in ms if _is_overdue(m.get("due_date"), m["status"] == "APPROVED")) +
                              sum(1 for t in ts if _is_overdue(t.get("deadline"), t["status"] == "DONE"))
                              ) if c["status"] in ACTIVE else 0
        other = c["freelancer_id"] if role == "CLIENT" else c["client_id"]
        c["other_name"] = _name(other)
    return rows
