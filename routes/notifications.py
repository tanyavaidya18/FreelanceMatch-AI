"""
Notification centre (Phase 20), prefix /notifications. Every query is scoped to the signed-in user.

  GET  /notifications/                     notifications.center       page; ?filter=all|unread &page=N
  GET  /notifications/api/recent           notifications.api_recent   {items:[{id,type,title,body,link,read,created_at}], unread}
  POST /notifications/<id>/read            notifications.mark_read
  POST /notifications/<id>/unread          notifications.mark_unread
  POST /notifications/read-all             notifications.read_all
Form posts redirect back to the centre; JSON/AJAX callers get {ok, unread}.
"""

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, session, url_for

from services import notification_service as ns
from utils.authz import login_required
from utils.common import clean_int, json_error, to_oid
from utils.limiter import rate_limit
from utils.pagination import paginate, parse_page_arg

notifications_bp = Blueprint("notifications", __name__, url_prefix="/notifications")
PER_PAGE = 15


def _uid():
    return session["user_id"]


def _wants_json():
    return request.is_json or request.accept_mimetypes.best == "application/json" or request.headers.get("X-Requested-With")


@notifications_bp.route("/")
@login_required
def center():
    try:
        from services.notification_extras import maybe_run_for_user
        maybe_run_for_user(_uid())
    except ImportError:
        pass
    flt = "unread" if request.args.get("filter") == "unread" else "all"
    page = parse_page_arg(request.args)
    _, total = ns.list_notifications(_uid(), flt == "unread", 1, 1)
    pagination = paginate(total, page, PER_PAGE)
    rows, _ = ns.list_notifications(_uid(), flt == "unread", pagination["page"], PER_PAGE)
    return render_template("notifications.html", items=[ns.public_view(r) for r in rows], pagination=pagination,
                           filter=flt, unread=ns.unread_count(_uid()))


@notifications_bp.route("/api/recent")
@login_required
@rate_limit("notif_recent", 120, 60)
def api_recent():
    limit = clean_int(request.args.get("limit"), 1, 30, 8)
    rows, _ = ns.list_notifications(_uid(), False, 1, limit)
    return jsonify(items=[ns.public_view(r) for r in rows], unread=ns.unread_count(_uid()))


def _toggle(notification_id, read):
    if to_oid(notification_id) is None or not ns.set_read(_uid(), notification_id, read):
        if _wants_json():
            return json_error("Notification not found.", 404)
        abort(404)
    if _wants_json():
        return jsonify(ok=True, read=read, unread=ns.unread_count(_uid()))
    return redirect(request.form.get("next_url") if _safe_next(request.form.get("next_url")) else url_for("notifications.center"))


def _safe_next(value):
    return isinstance(value, str) and value.startswith("/notifications") and not value.startswith("//")


@notifications_bp.route("/<notification_id>/read", methods=["POST"])
@login_required
def mark_read(notification_id):
    return _toggle(notification_id, True)


@notifications_bp.route("/<notification_id>/unread", methods=["POST"])
@login_required
def mark_unread(notification_id):
    return _toggle(notification_id, False)


@notifications_bp.route("/read-all", methods=["POST"])
@login_required
def read_all():
    count = ns.mark_all_read(_uid())
    if _wants_json():
        return jsonify(ok=True, marked=count, unread=0)
    flash("All notifications marked as read." if count else "Nothing to mark as read.", "success")
    return redirect(url_for("notifications.center"))
