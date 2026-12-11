"""
Portfolio items (Phase 21). Collection `portfolios`:
    user_id, title, description, project_url (https or ""), skills [str], image_file_ids [ObjectId],
    created_at, updated_at
Rules: freelancers only; every read/write for management is filtered by the session user's id, so one user can never
edit or delete another user's item (the item id from the URL is only ever combined with user_id); at most
MAX_ITEMS items per user and MAX_IMAGES images per item. Images go through utils.uploads (kind "image").
"""

from datetime import datetime, timezone

from utils.common import clean_str, clean_text, split_list, to_oid
from utils.db import get_db
from services.profile_service import normalize_url

MAX_ITEMS = 20
MAX_IMAGES = 4


class PortfolioError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def list_items(user_id):
    uid = to_oid(user_id)
    return list(get_db().portfolios.find({"user_id": uid}).sort("created_at", -1)) if uid else []


def get_item(user_id, item_id):
    """The item only if it belongs to `user_id` (None otherwise - callers answer 404)."""
    uid, iid = to_oid(user_id), to_oid(item_id)
    if uid is None or iid is None:
        return None
    return get_db().portfolios.find_one({"_id": iid, "user_id": uid})


def validate(form):
    errors = []
    title = clean_str(form.get("title"), 120)
    if not title:
        errors.append("A title is required.")
    description = clean_text(form.get("description"), 1500)
    try:
        url = normalize_url(form.get("project_url", ""))
    except ValueError as exc:
        errors.append("Project link: " + str(exc))
        url = ""
    skills = split_list(form.get("skills", ""), max_items=15, max_length=40)
    return errors, {"title": title, "description": description, "project_url": url, "skills": skills}


def create_item(user_id, cleaned, image_ids=()):
    uid = to_oid(user_id)
    db = get_db()
    if db.portfolios.count_documents({"user_id": uid}) >= MAX_ITEMS:
        raise PortfolioError(f"You can have at most {MAX_ITEMS} portfolio items. Delete one to add another.")
    now = datetime.now(timezone.utc)
    doc = dict(cleaned, user_id=uid, image_file_ids=list(image_ids)[:MAX_IMAGES], created_at=now, updated_at=now)
    return db.portfolios.insert_one(doc).inserted_id


def update_item(user_id, item_id, cleaned, add_image_ids=(), remove_image_ids=()):
    item = get_item(user_id, item_id)
    if item is None:
        raise PortfolioError("Portfolio item not found.")
    current = list(item.get("image_file_ids") or [])
    removed = [oid for oid in current if str(oid) in {str(r) for r in remove_image_ids}]
    kept = [oid for oid in current if oid not in removed]
    if len(kept) + len(add_image_ids) > MAX_IMAGES:
        raise PortfolioError(f"An item can have at most {MAX_IMAGES} images.")
    get_db().portfolios.update_one(
        {"_id": item["_id"], "user_id": item["user_id"]},
        {"$set": dict(cleaned, image_file_ids=kept + list(add_image_ids), updated_at=datetime.now(timezone.utc))})
    _delete_files(removed, item["user_id"])
    return True


def delete_item(user_id, item_id):
    item = get_item(user_id, item_id)
    if item is None:
        return False
    get_db().portfolios.delete_one({"_id": item["_id"], "user_id": item["user_id"]})
    _delete_files(item.get("image_file_ids") or [], item["user_id"])
    return True


def _delete_files(file_ids, owner_id):
    from utils.uploads import delete_file
    for fid in file_ids:
        doc = get_db().files.find_one({"_id": fid, "owner_id": owner_id})
        if doc:
            delete_file(doc)
