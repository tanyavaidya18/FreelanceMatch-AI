"""
Socket.IO event handlers for real-time messaging (Phase 20). Imported by extensions.init_realtime().

Security model
  * The Flask session (cookie) identifies the user (SocketIO(manage_session=False)); unauthenticated connects are
    refused. The connect `auth` payload must carry the session's CSRF token (same value as the page's meta tag).
  * Rooms: `user:<id>` is joined automatically (notifications, unread badge, presence); `conv:<id>` only after
    messaging_service confirms the user participates in that conversation.
  * Every event re-checks that the session user is still the user bound to the connection, validates its payload
    and delegates to messaging_service, which authorises again. Handlers answer with an ack dict {ok, ...}.

Events from the client:  join_conversation, leave_conversation, send_message, typing, mark_read, get_presence
Events to the client:    message, typing, presence, messages_read, unread_messages, conversation_updated, notification
"""

import hmac
import logging

from flask import request, session
from flask_socketio import ConnectionRefusedError, emit, join_room, leave_room

from extensions import socketio
from services import messaging_service as ms
from utils.common import to_oid

logger = logging.getLogger(__name__)

_sid_user = {}          # sid -> user id (str)


def _csrf_ok(auth):
    from flask import current_app
    if not current_app.config.get("CSRF_ENABLED", True):
        return True
    expected = session.get("_csrf_token")
    supplied = auth.get("csrf") if isinstance(auth, dict) else None
    return bool(expected and isinstance(supplied, str) and hmac.compare_digest(str(expected), supplied))


def _user():
    """The authenticated user id for this event, or None."""
    uid = session.get("user_id")
    if not uid or _sid_user.get(request.sid) != uid:
        return None
    return uid


def _broadcast_presence(user_id, online):
    for pid in set(ms.partner_ids(user_id)):
        try:
            from services.safety_service import is_blocked_between
            if is_blocked_between(user_id, pid):
                continue
        except Exception:
            pass
        emit("presence", {"user_id": str(user_id), "online": online}, to=f"user:{pid}")


@socketio.on("connect")
def on_connect(auth=None):
    uid = session.get("user_id")
    if not uid or to_oid(uid) is None:
        raise ConnectionRefusedError("unauthorized")
    if not _csrf_ok(auth):
        raise ConnectionRefusedError("csrf")
    _sid_user[request.sid] = uid
    join_room(f"user:{uid}")
    first = ms.connection_opened(uid)
    ms.touch_last_seen(uid)
    if first:
        _broadcast_presence(uid, True)
    emit("unread_messages", {"count": ms.unread_total(uid)})


@socketio.on("disconnect")
def on_disconnect(*_args):
    uid = _sid_user.pop(request.sid, None)
    if uid and ms.connection_closed(uid):
        _broadcast_presence(uid, False)


def _guard(data):
    """(user_id, conversation_id, error_ack)."""
    uid = _user()
    if uid is None:
        return None, None, {"ok": False, "error": "Not signed in."}
    if not isinstance(data, dict):
        return None, None, {"ok": False, "error": "Invalid request."}
    cid = data.get("conversation_id")
    if not isinstance(cid, str) or to_oid(cid) is None:
        return None, None, {"ok": False, "error": "Invalid conversation."}
    return uid, cid, None


@socketio.on("join_conversation")
def on_join(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    if ms.get_conversation(uid, cid) is None:
        return {"ok": False, "error": "Conversation not found."}
    join_room(f"conv:{cid}")
    ms.touch_last_seen(uid)
    return {"ok": True, "presence": ms.partner_presence(uid, cid)}


@socketio.on("leave_conversation")
def on_leave(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    leave_room(f"conv:{cid}")
    return {"ok": True}


@socketio.on("send_message")
def on_send(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    try:
        view = ms.send_message(uid, cid, data.get("body"), data.get("attachments"))
    except ms.MessagingError as exc:
        return {"ok": False, "error": exc.message, "status": exc.status}
    except Exception:
        logger.exception("send_message failed")
        return {"ok": False, "error": "Could not send the message."}
    ms.touch_last_seen(uid)
    return {"ok": True, "message": view, "client_id": str(data.get("client_id", ""))[:40]}


@socketio.on("typing")
def on_typing(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    if ms.get_conversation(uid, cid) is None:
        return {"ok": False, "error": "Conversation not found."}
    typing = bool(data.get("typing", True))
    if ms.typing_allowed(uid, cid, typing):
        emit("typing", {"conversation_id": cid, "user_id": str(uid), "typing": typing},
             to=f"conv:{cid}", include_self=False)
    return {"ok": True}


@socketio.on("mark_read")
def on_mark_read(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    try:
        total = ms.mark_read(uid, cid)
    except ms.MessagingError as exc:
        return {"ok": False, "error": exc.message}
    return {"ok": True, "unread": total}


@socketio.on("get_presence")
def on_presence(data=None):
    uid, cid, error = _guard(data)
    if error:
        return error
    try:
        return {"ok": True, "presence": ms.partner_presence(uid, cid)}
    except ms.MessagingError as exc:
        return {"ok": False, "error": exc.message}
