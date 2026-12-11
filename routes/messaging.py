"""
Messaging routes (Phase 20), prefix /messages. All routes require login and check conversation participation
in services/messaging_service (a non-participant gets 404 so conversation ids do not leak).

  GET  /messages/                          messaging.inbox          conversation list (+ ?q= search)
  GET|POST /messages/start/<user_id>       messaging.start          open (or create) a conversation, redirect to it
  GET  /messages/<conv_id>                 messaging.thread         conversation page
  GET  /messages/<conv_id>/history         messaging.history        JSON; ?before=<id> older, ?after=<id> polling
  POST /messages/<conv_id>/send            messaging.send           REST fallback (JSON, form, or multipart + file)
  POST /messages/<conv_id>/upload          messaging.upload         store one attachment, returns its metadata
  POST /messages/<conv_id>/read            messaging.read
  POST /messages/<conv_id>/block|unblock   messaging.block / messaging.unblock
  POST /messages/<conv_id>/report          messaging.report
  GET  /messages/api/conversations         messaging.api_conversations   JSON list (+ ?q=)
  GET  /messages/api/unread                messaging.api_unread
"""

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, session, url_for

from services import messaging_service as ms
from utils.authz import login_required
from utils.common import clean_str, clean_text, json_error, to_oid
from utils.limiter import rate_limit
from utils.uploads import UploadError, allow_uploads, save_upload

messaging_bp = Blueprint("messaging", __name__, url_prefix="/messages")


def _uid():
    return session["user_id"]


def _wants_json():
    return request.is_json or request.accept_mimetypes.best == "application/json" or request.headers.get("X-Requested-With")


def _fail(exc):
    if _wants_json():
        return json_error(exc.message, exc.status)
    if exc.status == 404:
        abort(404)
    flash(exc.message, "danger")
    return None


@messaging_bp.route("/")
@login_required
def inbox():
    q = clean_str(request.args.get("q", ""), 60)
    return render_template("messages_inbox.html", conversations=ms.list_conversations(_uid(), q), q=q,
                           current=None, can_use_realtime=True)


@messaging_bp.route("/start/<user_id>", methods=["GET", "POST"])
@login_required
def start(user_id):
    other = to_oid(user_id)
    if other is None:
        abort(404)
    project_id = request.values.get("project_id")
    try:
        conv = ms.get_or_create_conversation(_uid(), other, project_id if to_oid(project_id) else None)
    except ms.MessagingError as exc:
        flash(exc.message, "warning")
        return redirect(url_for("messaging.inbox"))
    return redirect(url_for("messaging.thread", conv_id=str(conv["_id"])))


@messaging_bp.route("/<conv_id>")
@login_required
def thread(conv_id):
    conv = ms.get_conversation(_uid(), conv_id)
    if conv is None:
        abort(404)
    view = ms.conversation_view(conv, _uid())
    page = ms.history(_uid(), conv_id, limit=30)
    ms.mark_read(_uid(), conv_id)
    view["unread"] = 0
    return render_template("messages_thread.html", conversations=ms.list_conversations(_uid()), q="", current=view,
                           messages=page["messages"], has_more=page["has_more"],
                           presence=ms.partner_presence(_uid(), conv_id), report_reasons=_reasons())


def _reasons():
    from services.safety_service import REPORT_REASONS
    return REPORT_REASONS


@messaging_bp.route("/<conv_id>/history")
@login_required
@rate_limit("msg_history", 120, 60)
def history(conv_id):
    try:
        limit = int(request.args.get("limit", 30))
    except ValueError:
        limit = 30
    try:
        data = ms.history(_uid(), conv_id, before=clean_str(request.args.get("before", ""), 24) or None,
                          after=clean_str(request.args.get("after", ""), 24) or None, limit=limit)
        data["presence"] = ms.partner_presence(_uid(), conv_id)
        data["unread_total"] = ms.unread_total(_uid())
    except ms.MessagingError as exc:
        return json_error(exc.message, exc.status)
    data["ok"] = True
    return jsonify(data)


@messaging_bp.route("/<conv_id>/send", methods=["POST"])
@login_required
@allow_uploads
def send(conv_id):
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload if hasattr(payload, "get") else {}
    body = payload.get("body", "")
    attachments = payload.get("attachments") if request.is_json else request.form.getlist("attachments")
    try:
        if ms.get_conversation(_uid(), conv_id) is None:
            raise ms.MessagingError("Conversation not found.", 404)
        ids = list(attachments or [])
        upload = request.files.get("file")
        if upload and upload.filename:
            try:
                doc = save_upload(upload, "attachment", to_oid(_uid()), {"type": "conversation", "id": conv_id})
            except UploadError as exc:
                raise ms.MessagingError(exc.message)
            ids.append(str(doc["_id"]))
        view = ms.send_message(_uid(), conv_id, body, ids)
    except ms.MessagingError as exc:
        if _wants_json():
            return json_error(exc.message, exc.status)
        if exc.status == 404:
            abort(404)
        flash(exc.message, "danger")
        return redirect(url_for("messaging.thread", conv_id=conv_id))
    if _wants_json():
        return jsonify(ok=True, message=view), 201
    return redirect(url_for("messaging.thread", conv_id=conv_id))


@messaging_bp.route("/<conv_id>/upload", methods=["POST"])
@login_required
@allow_uploads
@rate_limit("msg_upload", 20, 60)
def upload(conv_id):
    if ms.get_conversation(_uid(), conv_id) is None:
        return json_error("Conversation not found.", 404)
    try:
        doc = save_upload(request.files.get("file"), "attachment", to_oid(_uid()), {"type": "conversation", "id": conv_id})
    except UploadError as exc:
        return json_error(exc.message, 400)
    return jsonify(ok=True, attachment={"file_id": str(doc["_id"]), "name": doc["original_name"], "size": doc["size"],
                                        "mime": doc["mime"], "url": f"/files/{doc['_id']}"}), 201


@messaging_bp.route("/<conv_id>/read", methods=["POST"])
@login_required
def read(conv_id):
    try:
        total = ms.mark_read(_uid(), conv_id)
    except ms.MessagingError as exc:
        return json_error(exc.message, exc.status)
    return jsonify(ok=True, unread_total=total)


@messaging_bp.route("/<conv_id>/block", methods=["POST"])
@login_required
def block(conv_id):
    return _block(conv_id, True)


@messaging_bp.route("/<conv_id>/unblock", methods=["POST"])
@login_required
def unblock(conv_id):
    return _block(conv_id, False)


def _block(conv_id, blocked):
    try:
        ms.set_block(_uid(), conv_id, blocked)
    except ms.MessagingError as exc:
        return _fail(exc) or redirect(url_for("messaging.inbox"))
    if _wants_json():
        return jsonify(ok=True, blocked=blocked)
    flash("User blocked." if blocked else "User unblocked.", "success")
    return redirect(url_for("messaging.thread", conv_id=conv_id))


@messaging_bp.route("/<conv_id>/report", methods=["POST"])
@login_required
@rate_limit("msg_report", 10, 3600)
def report(conv_id):
    data = request.get_json(silent=True) if request.is_json else request.form
    data = data if hasattr(data, "get") else {}
    try:
        rid = ms.report_partner(_uid(), conv_id, data.get("reason", ""), clean_text(data.get("details", ""), 1000))
    except ms.MessagingError as exc:
        return _fail(exc) or redirect(url_for("messaging.thread", conv_id=conv_id))
    if _wants_json():
        return jsonify(ok=True, report_id=rid), 201
    flash("Thank you. Your report was sent to the moderators.", "success")
    return redirect(url_for("messaging.thread", conv_id=conv_id))


@messaging_bp.route("/api/conversations")
@login_required
def api_conversations():
    return jsonify(ok=True, conversations=ms.list_conversations(_uid(), request.args.get("q", "")),
                   unread_total=ms.unread_total(_uid()))


@messaging_bp.route("/api/unread")
@login_required
def api_unread():
    return jsonify(ok=True, count=ms.unread_total(_uid()))
