"""
Freelancer-only routes (Phase 3 dashboard + Phase 4 profile + Phase 10 recommendations).
Public freelancer browsing/viewing lives in routes/freelancers.py instead,
since those routes are for CLIENT users (and any logged-in user), not
restricted to FREELANCER.
"""

import logging

from flask import Blueprint, render_template, request, redirect, url_for, session, flash

from utils.authz import login_required, role_required
from utils.pagination import paginate, parse_page_arg
from services.freelancer_recommendation_service import (
    build_job_recommendations,
    build_project_recommendations,
)
from services.application_service import counts_for_freelancer
from services.explainability_service import attach_freelancer_explanations
from services.freelancer_service import (
    get_freelancer_dashboard_data,
    get_freelancer_profile,
    validate_freelancer_profile_input,
    update_freelancer_profile,
)

freelancer_bp = Blueprint("freelancer", __name__, url_prefix="/freelancer")

logger = logging.getLogger(__name__)
RECOMMENDATIONS_PER_PAGE = 10


@freelancer_bp.route("/dashboard")
@login_required
@role_required("FREELANCER")
def dashboard():
    data = get_freelancer_dashboard_data(session["user_id"])
    data["application_counts"] = counts_for_freelancer(session["user_id"])      # Phase 12
    return render_template("freelancer_dashboard.html", **data)


@freelancer_bp.route("/profile", methods=["GET", "POST"])
@login_required
@role_required("FREELANCER")
def profile():
    user_id = session["user_id"]
    from services.profile_service import completion, parse_freelancer_extras

    if request.method == "GET":
        profile_doc = get_freelancer_profile(user_id)
        return render_template("freelancer_profile.html", profile=profile_doc, name=session.get("name"),
                               completion=completion(profile_doc, user_id), own_id=user_id)

    errors = validate_freelancer_profile_input(request.form)
    extras, extra_errors, extra_view = parse_freelancer_extras(request.form)
    errors = errors + extra_errors
    if errors:
        for message in errors:
            flash(message, "danger")
        # Re-show the form with what the user typed (skills/portfolio need
        # to be turned back into a simple text form for re-display).
        shown = dict(request.form.to_dict(), **extra_view)
        shown["photo_file_id"] = (get_freelancer_profile(user_id) or {}).get("photo_file_id")
        return render_template(
            "freelancer_profile.html",
            profile=shown,
            name=session.get("name"),
            re_edit=True,
        )

    success = update_freelancer_profile(user_id, request.form, extras)
    if not success:
        flash(
            "Something went wrong while saving your profile. "
            "Please make sure the database is running and try again.",
            "danger",
        )
        return redirect(url_for("freelancer.profile"))

    flash("Profile updated successfully.", "success")
    return redirect(url_for("freelancer.dashboard"))


@freelancer_bp.route("/recommendations")
@login_required
@role_required("FREELANCER")
def recommended_projects():
    """
    Recommended projects for the LOGGED-IN freelancer (Phase 10).
      ?source=projects (default)  open projects posted on this platform
      ?source=jobs                real Upwork postings from the dataset
    There is deliberately NO freelancer id in the URL or the query string: the freelancer
    is always taken from the session, so nobody can request someone else's recommendations.
    """
    source = "jobs" if request.args.get("source") == "jobs" else "projects"
    user_id = session["user_id"]

    try:
        result = build_job_recommendations(user_id) if source == "jobs" else build_project_recommendations(user_id)
    except Exception:
        logger.exception("Recommendation generation failed for freelancer %s", user_id)
        flash("Recommendations could not be generated right now. Please try again later.", "danger")
        return redirect(url_for("freelancer.dashboard"))

    recommendations = result["recommendations"]
    pagination = paginate(len(recommendations), parse_page_arg(request.args), RECOMMENDATIONS_PER_PAGE)
    start = (pagination["page"] - 1) * RECOMMENDATIONS_PER_PAGE
    return render_template(
        "freelancer_recommended_projects.html",
        source=source,
        result=result,
        items=attach_freelancer_explanations(recommendations[start:start + RECOMMENDATIONS_PER_PAGE],
                                             result["profile"], result["text_model_used"]),
        pagination=pagination,
    )
