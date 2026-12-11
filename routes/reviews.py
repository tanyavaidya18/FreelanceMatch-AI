"""
Reviews and the public client profile (Phase 21).

  GET  /reviews/                      reviews.mine            reviews given / received / pending
  GET|POST /reviews/new/<project_id>  reviews.new             only the two parties of a COMPLETED contract
  GET  /clients/<user_id>             reviews.client_profile  public client page (signed-in users)
Reviews are immutable after submission (see services/review_service).
"""

from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for

from services import profile_service, review_service as rs
from utils.authz import login_required
from utils.common import to_oid

reviews_bp = Blueprint("reviews", __name__)           # explicit paths: it also serves /clients/<id>


@reviews_bp.route("/reviews/")
@login_required
def mine():
    uid = session["user_id"]
    return render_template("review_mine.html", received=rs.received(uid), given=rs.given(uid),
                           pending=rs.pending(uid), summary=rs.summary(uid))


@reviews_bp.route("/reviews/new/<project_id>", methods=["GET", "POST"])
@login_required
def new(project_id):
    uid = session["user_id"]
    try:
        context = rs.get_review_context(project_id, uid)
    except rs.ReviewError as exc:
        if exc.status in (403, 404):
            abort(exc.status)
        flash(exc.message, "warning")
        return redirect(url_for("reviews.mine"))
    if context["existing"] is not None:
        flash("You have already reviewed this project. Reviews cannot be changed once submitted.", "info")
        return redirect(url_for("reviews.mine"))
    if request.method == "POST":
        try:
            rs.create_review(uid, project_id, request.form.get("rating", ""), request.form.get("comment", ""))
        except rs.ReviewError as exc:
            if exc.status in (403, 404):
                abort(exc.status)
            flash(exc.message, "danger")
            return render_template("review_new.html", ctx=context, form=request.form), 400
        flash("Thanks! Your review was submitted.", "success")
        return redirect(url_for("reviews.mine"))
    return render_template("review_new.html", ctx=context, form={})


@reviews_bp.route("/clients/<user_id>")
@login_required
def client_profile(user_id):
    profile = profile_service.public_client_profile(user_id)
    if profile is None:
        abort(404)
    return render_template("review_client_profile.html", profile=profile,
                           reviews=rs.received(user_id, 20), actions=account_actions())


def account_actions():
    """Report/Block form targets, only when the account module registered matching endpoints."""
    from flask import current_app
    found = {}
    for rule in current_app.url_map.iter_rules():
        if rule.endpoint.startswith("account.") and "POST" in rule.methods:
            name = rule.endpoint.split(".", 1)[1]
            if "block" in name and "unblock" not in name and "block" not in found:
                found["block"] = rule
            elif "report" in name and "report" not in found:
                found["report"] = rule
    out = {}
    for key, rule in found.items():
        if set(rule.arguments) <= {"user_id"}:
            out[key] = {"endpoint": rule.endpoint, "arg": "user_id" in rule.arguments}
    return out
