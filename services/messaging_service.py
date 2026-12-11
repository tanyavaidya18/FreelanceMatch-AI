"""
Private messaging (Phase 20): 1:1 conversations between a CLIENT and a FREELANCER only.

Collections
  conversations  participants (2 ObjectIds, sorted), participant_key "a:b" (unique pair), project_id (optional),
                 last_message {body, sender_id, at, has_attachment}, unread {"<user_id>": n}, created_at, updated_at
  messages       conversation_id, sender_id, body (<= 2000), attachments [{file_id, name, size, mime}],
                 created_at, read_by [user ids]

Every function takes the acting user's id and checks participation itself, so callers (REST routes and Socket.IO
handlers) cannot forget to authorise. Message text is stored verbatim (control characters removed) and is only ever
rendered through Jinja autoescape / textContent, never as HTML.
"""

import logging
import re
import threading
import time

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from utils.common import aware, clean_str, clean_text, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

MAX_BODY = 2000
MAX_ATTACHMENTS = 5
MESSAGE_ROLES = ("CLIENT", "FREELANCER")
SEND_LIMIT = (30, 60)                  # messages per user per window (seconds)
TYPING_THROTTLE_SECONDS = 1.5
LAST_SEEN_THROTTLE_SECONDS = 60


class MessagingError(Exception):
    """`message` is safe to show to the user; `status` suggests an HTTP code."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------------------------------- helpers
def _iso(dt):
    dt = aware(dt)
    return dt.isoformat() if dt else None


def _oid(value):
    return value if isinstance(value, ObjectId) else to_oid(value)


def _emit(event, payload, room):
    """Push over Socket.IO if the real-time layer is running; never raises."""
    try:
        from extensions import socketio
        socketio.emit(event, payload, to=room)
    except Exception:
        logger.debug("socket emit failed", exc_info=True)


def pair_key(a, b):
    x, y = sorted([a, b])
    return [x, y], f"{x}:{y}"


def partner_of(conv, user_id):
    uid = _oid(user_id)
    for pid in conv.get("participants", []):
        if pid != uid:
            return pid
    return None


def can_message(user_a, user_b):
    """(ok, reason). Only a client and a freelancer can talk; admins are not messageable; no self-chat."""
    a, b = _oid(user_a), _oid(user_b)
    if a is None or b is None:
        return False, "Unknown user."
    if a == b:
        return False, "You cannot message yourself."
    users = {u["_id"]: u for u in get_db().users.find({"_id": {"$in": [a, b]}}, {"role": 1, "status": 1})}
    if a not in users or b not in users:
        return False, "Unknown user."
    roles = {users[a].get("role"), users[b].get("role")}
    if roles != set(MESSAGE_ROLES):
        return False, "Messaging is only available between a client and a freelancer."
    if users[b].get("status") in ("SUSPENDED", "BANNED", "DELETED"):
        return False, "This user cannot receive messages."
    return True, ""


def _safety():
    import services.safety_service as safety
    return safety


# --------------------------------------------------------------------------------------------- conversations
def get_or_create_conversation(user_id, other_id, project_id=None):
    uid, oid_ = _oid(user_id), _oid(other_id)
    ok, reason = can_message(uid, oid_)
    if not ok:
        raise MessagingError(reason, 403 if "only" in reason else 400)
    if _safety().is_blocked_between(uid, oid_):
        raise MessagingError("You cannot message this user.", 403)
    participants, key = pair_key(uid, oid_)
    db = get_db()
    conv = db.conversations.find_one({"participant_key": key})
    if conv:
        return conv
    now = utcnow()
    doc = {"participants": participants, "participant_key": key, "project_id": _oid(project_id) if project_id else None,
           "last_message": None, "unread": {str(uid): 0, str(oid_): 0}, "created_at": now, "updated_at": now}
    try:
        doc["_id"] = db.conversations.insert_one(doc).inserted_id
    except DuplicateKeyError:
        return db.conversations.find_one({"participant_key": key})
    return doc


def get_conversation(user_id, conversation_id):
    """The conversation if the user participates in it, else None (callers answer 404 so ids do not leak)."""
    uid, cid = _oid(user_id), _oid(conversation_id)
    if uid is None or cid is None:
        return None
    return get_db().conversations.find_one({"_id": cid, "participants": uid})


def _require(user_id, conversation_id):
    conv = get_conversation(user_id, conversation_id)
    if conv is None:
        raise MessagingError("Conversation not found.", 404)
    return conv


def conversation_view(conv, user_id, users=None):
    uid = _oid(user_id)
    pid = partner_of(conv, uid)
    partner = (users or {}).get(pid) or get_db().users.find_one({"_id": pid}, {"name": 1, "role": 1})
    last = conv.get("last_message") or {}
    safety = _safety()
    return {
        "id": str(conv["_id"]),
        "partner": {"id": str(pid), "name": (partner or {}).get("name", "Unknown user"),
                    "role": (partner or {}).get("role", "")},
        "project_id": str(conv["project_id"]) if conv.get("project_id") else None,
        "last_message": {"body": last.get("body", ""), "mine": last.get("sender_id") == uid,
                         "has_attachment": bool(last.get("has_attachment"))} if last else None,
        "unread": int((conv.get("unread") or {}).get(str(uid), 0)),
        "updated_at": _iso(conv.get("updated_at")),
        "online": is_online(pid) if not safety.is_blocked_between(uid, pid) else False,
        "i_blocked": safety.has_blocked(uid, pid),
        "blocked": safety.is_blocked_between(uid, pid),
    }


def list_conversations(user_id, q="", limit=50):
    """The user's conversations (only those with messages), newest first. `q` searches partner names and message text."""
    uid = _oid(user_id)
    if uid is None:
        return []
    db = get_db()
    query = {"participants": uid, "last_message": {"$ne": None}}
    convs = list(db.conversations.find(query).sort("updated_at", -1).limit(300))
    q = clean_str(q, 60)
    partner_ids = [partner_of(c, uid) for c in convs]
    users = {u["_id"]: u for u in db.users.find({"_id": {"$in": partner_ids}}, {"name": 1, "role": 1})}
    if q:
        pattern = {"$regex": re.escape(q), "$options": "i"}
        by_name = {u["_id"] for u in db.users.find({"_id": {"$in": partner_ids}, "name": pattern}, {"_id": 1})}
        conv_ids = [c["_id"] for c in convs]
        by_text = set(db.messages.distinct("conversation_id", {"conversation_id": {"$in": conv_ids}, "body": pattern}))
        convs = [c for c in convs if partner_of(c, uid) in by_name or c["_id"] in by_text]
    return [conversation_view(c, uid, users) for c in convs[:limit]]


def unread_total(user_id):
    """Total unread messages across the user's conversations (0 for anything unexpected; used by the sidebar badge)."""
    uid = _oid(user_id)
    if uid is None:
        return 0
    try:
        key = str(uid)
        return sum(int((c.get("unread") or {}).get(key, 0))
                   for c in get_db().conversations.find({"participants": uid}, {"unread": 1}))
    except Exception:
        return 0


# --------------------------------------------------------------------------------------------- messages
def message_view(msg, user_id=None):
    uid = _oid(user_id) if user_id else None
    read_by = msg.get("read_by") or []
    return {
        "id": str(msg["_id"]),
        "conversation_id": str(msg["conversation_id"]),
        "sender_id": str(msg["sender_id"]),
        "mine": uid is not None and msg["sender_id"] == uid,
        "body": msg.get("body", ""),
        "attachments": [{"file_id": str(a["file_id"]), "name": a.get("name", "file"), "size": a.get("size", 0),
                         "mime": a.get("mime", ""), "url": f"/files/{a['file_id']}"}
                        for a in msg.get("attachments") or []],
        "created_at": _iso(msg.get("created_at")),
        "read": any(r != msg["sender_id"] for r in read_by),
    }


def _validate_attachments(user_id, conv_id, file_ids):
    if file_ids in (None, ""):
        return []
    if not isinstance(file_ids, (list, tuple)) or len(file_ids) > MAX_ATTACHMENTS:
        raise MessagingError(f"You can attach up to {MAX_ATTACHMENTS} files.")
    db = get_db()
    out, seen = [], set()
    for raw in file_ids:
        fid = to_oid(raw) if isinstance(raw, str) else None
        if fid is None or fid in seen:
            raise MessagingError("Invalid attachment.")
        seen.add(fid)
        doc = db.files.find_one({"_id": fid})
        ctx = (doc or {}).get("context") or {}
        if (doc is None or doc.get("owner_id") != user_id or doc.get("kind") != "attachment"
                or ctx.get("type") != "conversation" or to_oid(ctx.get("id")) != conv_id):
            raise MessagingError("Invalid attachment.")
        if db.messages.find_one({"attachments.file_id": fid}, {"_id": 1}):
            raise MessagingError("That file was already sent.")
        out.append({"file_id": fid, "name": doc.get("original_name", "file"), "size": doc.get("size", 0),
                    "mime": doc.get("mime", "")})
    return out


def send_message(user_id, conversation_id, body, attachment_ids=None, rate_limit=True):
    """Store and broadcast one message. Raises MessagingError. Returns message_view dict."""
    uid = _oid(user_id)
    conv = _require(uid, conversation_id)
    if not isinstance(body, str):
        raise MessagingError("Message text is invalid.")
    body = clean_text(body, MAX_BODY + 1)
    if len(body) > MAX_BODY:
        raise MessagingError(f"Messages are limited to {MAX_BODY} characters.")
    attachments = _validate_attachments(uid, conv["_id"], attachment_ids)
    if not body and not attachments:
        raise MessagingError("Write a message or attach a file.")
    pid = partner_of(conv, uid)
    ok, reason = can_message(uid, pid)
    if not ok:
        raise MessagingError(reason, 403)
    if _safety().is_blocked_between(uid, pid):
        raise MessagingError("You cannot message this user.", 403)
    if rate_limit:
        from utils.limiter import allow
        if not allow(f"msg|{uid}", *SEND_LIMIT):
            raise MessagingError("You are sending messages too quickly. Please wait a moment.", 429)

    db = get_db()
    now = utcnow()
    msg = {"conversation_id": conv["_id"], "sender_id": uid, "body": body, "attachments": attachments,
           "created_at": now, "read_by": [uid]}
    msg["_id"] = db.messages.insert_one(msg).inserted_id
    preview = body[:140] if body else "Attachment"
    db.conversations.update_one(
        {"_id": conv["_id"]},
        {"$set": {"last_message": {"body": preview, "sender_id": uid, "at": now, "has_attachment": bool(attachments)},
                  "updated_at": now},
         "$inc": {f"unread.{pid}": 1}})
    view = message_view(msg)
    _emit("message", dict(view, mine=False), f"conv:{conv['_id']}")
    _emit("unread_messages", {"count": unread_total(pid), "conversation_id": str(conv["_id"])}, f"user:{pid}")
    _emit("conversation_updated", {"conversation_id": str(conv["_id"]), "preview": preview}, f"user:{pid}")
    _notify_recipient(conv, uid, pid, body or "Sent an attachment")
    return message_view(msg, uid)


def _notify_recipient(conv, sender_id, recipient_id, text):
    """One 'message' notification per conversation while the previous one is still unread."""
    try:
        if _safety().has_blocked(recipient_id, sender_id):
            return
        from services.notification_service import notify
        db = get_db()
        cid = str(conv["_id"])
        existing = db.notifications.find_one({"user_id": recipient_id, "type": "message", "read": False,
                                              "meta.conversation_id": cid})
        sender = db.users.find_one({"_id": sender_id}, {"name": 1}) or {}
        title = f"New message from {sender.get('name', 'a user')}"
        if existing:
            db.notifications.update_one({"_id": existing["_id"]},
                                        {"$set": {"body": text[:140], "title": title, "created_at": utcnow()}})
            return
        notify(recipient_id, "message", title, body=text[:140], link=f"/messages/{cid}",
               meta={"conversation_id": cid})
    except Exception:
        logger.exception("message notification failed")


def history(user_id, conversation_id, before=None, after=None, limit=30):
    """
    Messages oldest-first. `before=<message id>` pages backwards (older); `after=<message id>` returns newer ones
    (polling fallback). Returns {"messages": [...], "has_more": bool}.
    """
    uid = _oid(user_id)
    conv = _require(uid, conversation_id)
    limit = max(1, min(int(limit or 30), 100))
    query = {"conversation_id": conv["_id"]}
    if after:
        aid = to_oid(after) if isinstance(after, str) else None
        if aid is None:
            raise MessagingError("Invalid cursor.")
        query["_id"] = {"$gt": aid}
        rows = list(get_db().messages.find(query).sort("_id", 1).limit(limit + 1))
        has_more = len(rows) > limit
        rows = rows[:limit]
    else:
        if before:
            bid = to_oid(before) if isinstance(before, str) else None
            if bid is None:
                raise MessagingError("Invalid cursor.")
            query["_id"] = {"$lt": bid}
        rows = list(get_db().messages.find(query).sort("_id", -1).limit(limit + 1))
        has_more = len(rows) > limit
        rows = list(reversed(rows[:limit]))
    return {"messages": [message_view(m, uid) for m in rows], "has_more": has_more}


def mark_read(user_id, conversation_id):
    """Mark everything from the partner as read; clears this user's counter. Returns the new total unread."""
    uid = _oid(user_id)
    conv = _require(uid, conversation_id)
    db = get_db()
    result = db.messages.update_many({"conversation_id": conv["_id"], "sender_id": {"$ne": uid}, "read_by": {"$ne": uid}},
                                     {"$addToSet": {"read_by": uid}})
    db.conversations.update_one({"_id": conv["_id"]}, {"$set": {f"unread.{uid}": 0}})
    db.notifications.update_many({"user_id": uid, "type": "message", "meta.conversation_id": str(conv["_id"])},
                                 {"$set": {"read": True}})
    total = unread_total(uid)
    _emit("unread_messages", {"count": total, "conversation_id": str(conv["_id"])}, f"user:{uid}")
    if result.modified_count:
        _emit("messages_read", {"conversation_id": str(conv["_id"]), "reader_id": str(uid)}, f"conv:{conv['_id']}")
    return total


# --------------------------------------------------------------------------------------------- block / report
def set_block(user_id, conversation_id, blocked):
    conv = _require(user_id, conversation_id)
    pid = partner_of(conv, user_id)
    safety = _safety()
    try:
        return safety.block_user(user_id, pid) if blocked else safety.unblock_user(user_id, pid)
    except safety.SafetyError as exc:
        raise MessagingError(exc.message)


def report_partner(user_id, conversation_id, reason, details=""):
    conv = _require(user_id, conversation_id)
    safety = _safety()
    try:
        return safety.report_user(user_id, partner_of(conv, user_id), reason, details, conversation_id=conv["_id"])
    except safety.SafetyError as exc:
        raise MessagingError(exc.message)


# --------------------------------------------------------------------------------------------- presence & typing
_presence_lock = threading.Lock()
_connections = {}              # user id (str) -> number of live socket connections
_last_seen_written = {}        # user id (str) -> monotonic time of the last last_seen DB write
_typing_last = {}              # (user id, conversation id) -> monotonic time of last relayed typing event


def reset_realtime_state():
    with _presence_lock:
        _connections.clear()
        _last_seen_written.clear()
        _typing_last.clear()


def is_online(user_id):
    with _presence_lock:
        return _connections.get(str(user_id), 0) > 0


def connection_opened(user_id):
    """True when this is the user's first connection (they just came online)."""
    with _presence_lock:
        _connections[str(user_id)] = _connections.get(str(user_id), 0) + 1
        return _connections[str(user_id)] == 1


def connection_closed(user_id):
    """True when the user's last connection closed (they just went offline); updates last_seen."""
    key = str(user_id)
    with _presence_lock:
        count = _connections.get(key, 0) - 1
        if count <= 0:
            _connections.pop(key, None)
        else:
            _connections[key] = count
        gone = count <= 0
    if gone:
        touch_last_seen(user_id, force=True)
    return gone


def touch_last_seen(user_id, force=False):
    key = str(user_id)
    now = time.monotonic()
    with _presence_lock:
        if not force and now - _last_seen_written.get(key, -1e9) < LAST_SEEN_THROTTLE_SECONDS:
            return False
        _last_seen_written[key] = now
    try:
        get_db().users.update_one({"_id": _oid(user_id)}, {"$set": {"last_seen": utcnow()}})
    except Exception:
        logger.debug("last_seen update failed", exc_info=True)
    return True


def typing_allowed(user_id, conversation_id, typing=True):
    """Throttle relayed 'typing' events; a 'stopped typing' event always passes."""
    if not typing:
        return True
    key = (str(user_id), str(conversation_id))
    now = time.monotonic()
    with _presence_lock:
        if now - _typing_last.get(key, -1e9) < TYPING_THROTTLE_SECONDS:
            return False
        _typing_last[key] = now
        if len(_typing_last) > 20000:
            _typing_last.clear()
    return True


def partner_ids(user_id):
    """Users who share a conversation with this user (the only people who may see their presence)."""
    uid = _oid(user_id)
    if uid is None:
        return []
    return [partner_of(c, uid) for c in get_db().conversations.find({"participants": uid}, {"participants": 1})]


def partner_presence(user_id, conversation_id):
    """{"online": bool, "last_seen": iso|None} of the partner; participants only; hidden when blocked."""
    uid = _oid(user_id)
    conv = _require(uid, conversation_id)
    pid = partner_of(conv, uid)
    if _safety().is_blocked_between(uid, pid):
        return {"online": False, "last_seen": None}
    user = get_db().users.find_one({"_id": pid}, {"last_seen": 1}) or {}
    return {"online": is_online(pid), "last_seen": _iso(user.get("last_seen"))}
