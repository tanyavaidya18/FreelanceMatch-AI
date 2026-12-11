"""
Two-way reviews (Phase 21).

Who may review: only the two parties of a project contract whose status is COMPLETED review each other
(client -> freelancer and freelancer -> client). One review per reviewer per project (unique index
(project_id, reviewer_id) from utils/migrate + an explicit check here). Rating is an integer 1-5, comment <= 1000
characters, no self-review. Reviews are IMMUTABLE once submitted: there is no edit or delete in the application
(an administrator can remove abusive content directly in the database); this keeps ratings trustworthy.

Collection `reviews`: project_id, contract_id, reviewer_id, reviewee_id, reviewer_role, reviewee_role, rating,
comment, created_at.

After a review the reviewee's `rating` (average, 2 decimals) and `review_count` on their `freelancers` / `clients`
document are recomputed from ALL their reviews (not incrementally), so the numbers can never drift.
"""

import logging

from pymongo.errors import DuplicateKeyError

from utils.common import clean_text, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)
COMMENT_MAX = 1000


class ReviewError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status           # 403 not a party / 404 unknown / 400 invalid or duplicate


def parse_rating(value):
    """Integer 1-5 or None (strings like '4' accepted; '4.5', booleans, 0, 6 rejected)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value.isdigit():
            return None
        value = int(value)
    if isinstance(value, float):
        if value != int(value):
            return None
        value = int(value)
    if isinstance(value, int) and 1 <= value <= 5:
        return value
    return None


def _contract(project_id):
    pid = to_oid(project_id)
    return get_db().project_contracts.find_one({"project_id": pid}) if pid else None


def reviewee_for(contract, user_id):
    """The other party of the contract, or None when `user_id` is not a party."""
    uid = to_oid(user_id)
    if uid == contract.get("client_id"):
        return contract["freelancer_id"], "CLIENT", "FREELANCER"
    if uid == contract.get("freelancer_id"):
        return contract["client_id"], "FREELANCER", "CLIENT"
    return None


def get_review_context(project_id, user_id):
    """For the review form: contract, reviewee name, existing review. Raises ReviewError (404/403/400)."""
    contract = _contract(project_id)
    if contract is None:
        raise ReviewError("Project not found.", 404)
    party = reviewee_for(contract, user_id)
    if party is None:
        raise ReviewError("Only the client and the freelancer of this project can review each other.", 403)
    if contract.get("status") != "COMPLETED":
        raise ReviewError("Reviews open once the project is marked completed.", 400)
    reviewee_id = party[0]
    db = get_db()
    existing = db.reviews.find_one({"project_id": contract["project_id"], "reviewer_id": to_oid(user_id)})
    reviewee = db.users.find_one({"_id": reviewee_id}, {"name": 1}) or {}
    return {"contract": contract, "reviewee_id": reviewee_id, "reviewee_name": reviewee.get("name") or "the other party",
            "existing": existing}


def create_review(reviewer_id, project_id, rating, comment):
    """Create the review and update the reviewee's aggregates. Returns the review id. Raises ReviewError."""
    context = get_review_context(project_id, reviewer_id)         # 404 / 403 / not completed
    contract = context["contract"]
    reviewer = to_oid(reviewer_id)
    party = reviewee_for(contract, reviewer)
    reviewee_id, reviewer_role, reviewee_role = party
    if reviewee_id == reviewer:
        raise ReviewError("You cannot review yourself.", 403)
    value = parse_rating(rating)
    if value is None:
        raise ReviewError("Please choose a rating from 1 to 5.")
    if isinstance(comment, str) and len(comment.strip()) > COMMENT_MAX:
        raise ReviewError(f"Your comment is too long (limit {COMMENT_MAX} characters).")
    comment = clean_text(comment, COMMENT_MAX)
    db = get_db()
    if context["existing"] is not None:
        raise ReviewError("You have already reviewed this project. Reviews cannot be changed once submitted.")
    doc = {"project_id": contract["project_id"], "contract_id": contract["_id"], "reviewer_id": reviewer,
           "reviewee_id": reviewee_id, "reviewer_role": reviewer_role, "reviewee_role": reviewee_role,
           "rating": value, "comment": comment, "created_at": utcnow()}
    try:
        review_id = db.reviews.insert_one(doc).inserted_id
    except DuplicateKeyError:
        raise ReviewError("You have already reviewed this project. Reviews cannot be changed once submitted.")
    if db.reviews.count_documents({"project_id": contract["project_id"], "reviewer_id": reviewer}) > 1:
        db.reviews.delete_one({"_id": review_id})                  # race without a unique index: keep the first
        raise ReviewError("You have already reviewed this project. Reviews cannot be changed once submitted.")
    recompute_rating(reviewee_id, reviewee_role)
    try:
        from services.notification_service import notify
        from utils.audit import log_activity
        who = (db.users.find_one({"_id": reviewer}, {"name": 1}) or {}).get("name") or "Someone"
        notify(reviewee_id, "review", f"{who} left you a {value}-star review",
               body=(comment[:140] if comment else ""), link="/reviews/")
        log_activity(reviewer, "review_created", "review", review_id, contract["project_id"], {"rating": value})
    except Exception:
        logger.exception("Review side effects failed")
    return review_id


def recompute_rating(user_id, role):
    """Set rating (mean, 2 dp) and review_count on the reviewee's profile from all their reviews."""
    uid = to_oid(user_id)
    db = get_db()
    ratings = [r["rating"] for r in db.reviews.find({"reviewee_id": uid}, {"rating": 1})]
    count = len(ratings)
    average = round(sum(ratings) / count, 2) if count else 0
    coll = db.freelancers if role == "FREELANCER" else db.clients
    coll.update_one({"user_id": uid}, {"$set": {"rating": average, "review_count": count}})
    return average, count


def _decorate(rows):
    db = get_db()
    ids = {r["reviewer_id"] for r in rows} | {r["reviewee_id"] for r in rows}
    names = {u["_id"]: u.get("name") for u in db.users.find({"_id": {"$in": list(ids)}}, {"name": 1})}
    pids = {r["project_id"] for r in rows}
    titles = {p["_id"]: p.get("title") for p in db.projects.find({"_id": {"$in": list(pids)}}, {"title": 1})}
    for r in rows:
        r["reviewer_name"] = names.get(r["reviewer_id"]) or "Former user"
        r["reviewee_name"] = names.get(r["reviewee_id"]) or "Former user"
        r["project_title"] = titles.get(r["project_id"]) or "Project"
    return rows


def received(user_id, limit=50):
    uid = to_oid(user_id)
    rows = list(get_db().reviews.find({"reviewee_id": uid}).sort("created_at", -1).limit(limit)) if uid else []
    return _decorate(rows)


def given(user_id, limit=50):
    uid = to_oid(user_id)
    rows = list(get_db().reviews.find({"reviewer_id": uid}).sort("created_at", -1).limit(limit)) if uid else []
    return _decorate(rows)


def pending(user_id):
    """Completed contracts of this user that they have not reviewed yet."""
    uid = to_oid(user_id)
    if uid is None:
        return []
    db = get_db()
    contracts = list(db.project_contracts.find(
        {"status": "COMPLETED", "$or": [{"client_id": uid}, {"freelancer_id": uid}]}).sort("completed_at", -1))
    done = {r["project_id"] for r in db.reviews.find({"reviewer_id": uid}, {"project_id": 1})}
    out = []
    for c in contracts:
        if c["project_id"] in done:
            continue
        other = c["freelancer_id"] if c["client_id"] == uid else c["client_id"]
        c["other_name"] = (db.users.find_one({"_id": other}, {"name": 1}) or {}).get("name") or "the other party"
        out.append(c)
    return out


def summary(user_id):
    uid = to_oid(user_id)
    rows = [r["rating"] for r in get_db().reviews.find({"reviewee_id": uid}, {"rating": 1})] if uid else []
    return {"count": len(rows), "average": round(sum(rows) / len(rows), 2) if rows else 0}
