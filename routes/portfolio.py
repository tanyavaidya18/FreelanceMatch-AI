"""
Portfolio and profile photo (Phase 21), prefix /portfolio.

  GET  /portfolio/                    portfolio.manage        list + add form (freelancers)
  POST /portfolio/add                 portfolio.add           create item (+ up to 4 images)
  GET|POST /portfolio/<id>/edit       portfolio.edit          edit own item, add/remove images
  POST /portfolio/<id>/delete         portfolio.delete
  POST /portfolio/photo               portfolio.photo         upload own profile photo (freelancer or client)
  POST /portfolio/photo/remove        portfolio.photo_remove
Every item lookup is combined with the session user id, so someone else's id answers 404.
"""

from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for

from services import portfolio_service as ps
from services import profile_service
from utils.audit import log_activity
from utils.authz import login_required, role_required
from utils.common import to_oid
from utils.uploads import UploadError, allow_uploads, delete_file, save_upload
from utils.db import get_db

portfolio_bp = Blueprint("portfolio", __name__, url_prefix="/portfolio")


def _upload_images(files, owner_id, limit):
    """Validate/store images; on any failure delete those already stored and raise UploadError."""
    stored = []
    try:
        for f in [x for x in files if x and x.filename][:limit + 1]:
            if len(stored) >= limit:
                raise UploadError(f"You can upload at most {limit} images per item.")
            stored.append(save_upload(f, "image", owner_id, {"type": "portfolio"}))
    except UploadError:
        for doc in stored:
            delete_file(doc)
        raise
    return stored


@portfolio_bp.route("/")
@login_required
@role_required("FREELANCER")
def manage():
    return render_template("portfolio_manage.html", items=ps.list_items(session["user_id"]), max_items=ps.MAX_ITEMS,
                           max_images=ps.MAX_IMAGES, form={})


@portfolio_bp.route("/add", methods=["POST"])
@login_required
@role_required("FREELANCER")
@allow_uploads
def add():
    uid = session["user_id"]
    errors, cleaned = ps.validate(request.form)
    docs = []
    if not errors:
        try:
            docs = _upload_images(request.files.getlist("images"), to_oid(uid), ps.MAX_IMAGES)
        except UploadError as exc:
            errors.append(exc.message)
    if not errors:
        try:
            item_id = ps.create_item(uid, cleaned, [d["_id"] for d in docs])
            log_activity(uid, "portfolio_created", "portfolio", item_id)
            flash("Portfolio item added.", "success")
            return redirect(url_for("portfolio.manage"))
        except ps.PortfolioError as exc:
            errors.append(exc.message)
            for d in docs:
                delete_file(d)
    for message in errors:
        flash(message, "danger")
    return render_template("portfolio_manage.html", items=ps.list_items(uid), max_items=ps.MAX_ITEMS,
                           max_images=ps.MAX_IMAGES, form=request.form), 400


@portfolio_bp.route("/<item_id>/edit", methods=["GET", "POST"])
@login_required
@role_required("FREELANCER")
@allow_uploads
def edit(item_id):
    uid = session["user_id"]
    item = ps.get_item(uid, item_id)
    if item is None:
        abort(404)
    if request.method == "GET":
        return render_template("portfolio_form.html", item=item, max_images=ps.MAX_IMAGES)
    errors, cleaned = ps.validate(request.form)
    docs = []
    if not errors:
        try:
            room = ps.MAX_IMAGES
            docs = _upload_images(request.files.getlist("images"), to_oid(uid), room)
            ps.update_item(uid, item_id, cleaned, [d["_id"] for d in docs], request.form.getlist("remove_image"))
            flash("Portfolio item updated.", "success")
            return redirect(url_for("portfolio.manage"))
        except UploadError as exc:
            errors.append(exc.message)
        except ps.PortfolioError as exc:
            errors.append(exc.message)
            for d in docs:
                delete_file(d)
    for message in errors:
        flash(message, "danger")
    return render_template("portfolio_form.html", item=dict(item, **cleaned), max_images=ps.MAX_IMAGES), 400


@portfolio_bp.route("/<item_id>/delete", methods=["POST"])
@login_required
@role_required("FREELANCER")
def delete(item_id):
    if not ps.delete_item(session["user_id"], item_id):
        abort(404)
    flash("Portfolio item deleted.", "success")
    return redirect(url_for("portfolio.manage"))


def _profile_redirect():
    return redirect(url_for("freelancer.profile" if session.get("role") == "FREELANCER" else "client.profile"))


@portfolio_bp.route("/photo", methods=["POST"])
@login_required
@role_required("FREELANCER", "CLIENT")
@allow_uploads
def photo():
    uid = session["user_id"]
    try:
        doc = save_upload(request.files.get("photo"), "image", to_oid(uid), {"type": "profile_photo"})
    except UploadError as exc:
        flash(exc.message, "danger")
        return _profile_redirect()
    profile_service.set_profile_photo(uid, session["role"], doc)
    flash("Profile photo updated.", "success")
    return _profile_redirect()


@portfolio_bp.route("/photo/remove", methods=["POST"])
@login_required
@role_required("FREELANCER", "CLIENT")
def photo_remove():
    profile_service.remove_profile_photo(session["user_id"], session["role"])
    flash("Profile photo removed.", "success")
    return _profile_redirect()
