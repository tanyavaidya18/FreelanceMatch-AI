"""
Extra notification producers (Phase 20): recommendation digests and deadline reminders.

  notify_recommendations(user_id, items)    one "recommendation" notification summarising new matches (max one a day)
  send_deadline_reminders(now=None, within_days=3, user_id=None)
        scans project_contracts, milestones and tasks (field `due_date`) that are not finished and due within
        `within_days` days (or overdue by at most 7 days) and sends a "deadline" notification to the people involved.
        At most ONE reminder per item per recipient per calendar day (UTC).
  maybe_run_for_user(user_id)               hourly-throttled, per-user variant called when the centre page opens

Run for everyone (e.g. from cron):   python -m services.notification_extras
"""

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from utils.common import aware, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

DONE_STATUS = {"contract": {"COMPLETED", "CANCELLED"}, "milestone": {"APPROVED"}, "task": {"DONE"}}
OVERDUE_GRACE_DAYS = 7
_throttle = {}
_throttle_lock = threading.Lock()
THROTTLE_SECONDS = 3600


def notify_recommendations(user_id, items):
    """
    items: list of dicts with at least a "title" (optionally "link"). Creates one notification naming the top three.
    Returns the notification id, or None (no items / already sent today).
    """
    from services.notification_service import notify
    uid = to_oid(user_id)
    if uid is None or not items:
        return None
    titles = [str(i.get("title", "")).strip() for i in items if isinstance(i, dict) and i.get("title")]
    if not titles:
        return None
    today = utcnow().strftime("%Y-%m-%d")
    db = get_db()
    if db.notifications.find_one({"user_id": uid, "type": "recommendation", "meta.day": today}, {"_id": 1}):
        return None
    link = next((i.get("link") for i in items if isinstance(i, dict) and i.get("link")), "")
    shown = titles[:3]
    extra = len(titles) - len(shown)
    body = "; ".join(shown) + (f" and {extra} more" if extra > 0 else "")
    return notify(uid, "recommendation", f"{len(titles)} new recommendation{'s' if len(titles) != 1 else ''} for you",
                  body=body, link=link or "", meta={"day": today, "count": len(titles)})


def _as_datetime(value):
    if isinstance(value, datetime):
        return aware(value)
    if isinstance(value, str):
        try:
            return aware(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


def _due_items(db, project_ids=None):
    """Yield (kind, doc, recipients[ObjectId], title) for unfinished items with a due date."""
    pquery = {} if project_ids is None else {"project_id": {"$in": project_ids}}
    contracts = {c["project_id"]: c for c in db.project_contracts.find(pquery)}
    projects = {p["_id"]: p.get("title", "your project")
                for p in db.projects.find({"_id": {"$in": list(contracts)}}, {"title": 1})} if contracts else {}
    for pid, contract in contracts.items():
        people = [x for x in (contract.get("client_id"), contract.get("freelancer_id")) if x]
        if contract.get("status") not in DONE_STATUS["contract"] and contract.get("due_date"):
            yield "contract", contract, people, projects.get(pid, "your project")
    for kind, coll in (("milestone", db.milestones), ("task", db.tasks)):
        for doc in coll.find({"project_id": {"$in": list(contracts)}, "due_date": {"$ne": None}}):
            if doc.get("status") in DONE_STATUS[kind]:
                continue
            contract = contracts[doc["project_id"]]
            if kind == "task" and doc.get("assignee_id"):
                people = [doc["assignee_id"]]
            elif kind == "milestone":
                people = [x for x in (contract.get("client_id"), contract.get("freelancer_id")) if x]
            else:
                people = [contract.get("freelancer_id")] if contract.get("freelancer_id") else []
            yield kind, doc, people, projects.get(doc["project_id"], "your project")


def send_deadline_reminders(now=None, within_days=3, user_id=None):
    """Returns the number of reminders created. `user_id` limits the scan to one user's projects."""
    from services.notification_service import notify
    now = aware(now) if now else utcnow()
    horizon = now + timedelta(days=within_days)
    earliest = now - timedelta(days=OVERDUE_GRACE_DAYS)
    day = now.strftime("%Y-%m-%d")
    db = get_db()
    only = to_oid(user_id) if user_id else None
    project_ids = None
    if only is not None:
        project_ids = [c["project_id"] for c in db.project_contracts.find(
            {"$or": [{"client_id": only}, {"freelancer_id": only}]}, {"project_id": 1})]
        if not project_ids:
            return 0
    sent = 0
    for kind, doc, people, project_title in _due_items(db, project_ids):
        due = _as_datetime(doc.get("due_date"))
        if due is None or due > horizon or due < earliest:
            continue
        label = doc.get("title") or ("Project contract" if kind == "contract" else kind.title())
        overdue = due < now
        for person in people:
            if only is not None and person != only:
                continue
            if db.notifications.find_one({"user_id": person, "type": "deadline", "meta.item_id": str(doc["_id"]),
                                          "meta.day": day}, {"_id": 1}):
                continue
            when = due.strftime("%d %b %Y")
            title = (f"Overdue: {label}" if overdue else f"Due soon: {label}")
            body = f"{project_title} - {'was due' if overdue else 'due'} {when}."
            if notify(person, "deadline", title, body=body, link="/workspace",
                      meta={"item_type": kind, "item_id": str(doc["_id"]), "day": day,
                            "project_id": str(doc["project_id"])}):
                sent += 1
    return sent


def maybe_run_for_user(user_id):
    """Run the reminder scan for one user at most once an hour (in-process throttle). Never raises."""
    key = str(user_id)
    now = time.monotonic()
    with _throttle_lock:
        if now - _throttle.get(key, -1e9) < THROTTLE_SECONDS:
            return 0
        _throttle[key] = now
    try:
        return send_deadline_reminders(user_id=user_id)
    except Exception:
        logger.exception("deadline reminder scan failed")
        return 0


def reset_throttle():
    with _throttle_lock:
        _throttle.clear()


if __name__ == "__main__":      # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    from app import app as flask_app
    with flask_app.app_context():
        print(f"Created {send_deadline_reminders()} deadline reminder(s).")
