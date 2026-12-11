"""
Client-only routes:
  Phase 3: dashboard
  Phase 5: own profile edit + full project CRUD, with ownership enforced
           server-side on every write (edit/delete/status change).
  Phase 9: recommended freelancers for one of the client's own projects
           (owner or admin only).
"""

from flask import Blueprint, render_template, request, redirect, url_for, session, flash, abort

import logging

from utils.authz import login_required, role_required
from utils.pagination import paginate, parse_page_arg
from services.client_service import (
    get_client_dashboard_data,
    get_client_profile,
    update_client_profile,
)
from services.project_service import (
    validate_project_input,
    create_project,
    get_project_by_id,
    get_projects_for_client,
    update_project,
    delete_project,
)
from services.application_service import application_counts_by_project, counts_for_client, counts_for_project
from services.recommendation_service import build_recommendations
from services.explainability_service import attach_client_explanations

logger = logging.getLogger(__name__)
RECOMMENDATIONS_PER_PAGE = 10

client_bp = Blueprint("client", __name__, url_prefix="/client")


@client_bp.route("/dashboard")
@login_required
@role_required("CLIENT")
def dashboard():
    data = get_client_dashboard_data(session["user_id"])
    counts = counts_for_client(session["user_id"])          # Phase 12
    data["application_total"] = counts["ALL"]
    data["application_pending"] = counts["PENDING"]
    return render_template("client_dashboard.html", **data)


@client_bp.route("/profile", methods=["GET", "POST"])
@login_required
@role_required("CLIENT")
def profile():
    user_id = session["user_id"]

    if request.method == "GET":
        profile_doc = get_client_profile(user_id)
        return render_template("client_profile.html", profile=profile_doc, name=session.get("name"),
                               own_id=user_id)

    from services.profile_service import validate_client_profile_input
    errors, extras = validate_client_profile_input(request.form)
    if errors:
        for message in errors:
            flash(message, "danger")
        return render_template("client_profile.html", profile=dict(request.form.to_dict()), name=session.get("name"))
    update_client_profile(user_id, request.form, extras)
    flash("Profile updated successfully.", "success")
    return redirect(url_for("client.dashboard"))


@client_bp.route("/projects")
@login_required
@role_required("CLIENT")
def my_projects():
    projects = get_projects_for_client(session["user_id"])
    return render_template("my_projects.html", projects=projects,
                           application_counts=application_counts_by_project(session["user_id"]))


@client_bp.route("/projects/create", methods=["GET", "POST"])
@login_required
@role_required("CLIENT")
def create_project_route():
    if request.method == "GET":
        return render_template("create_project.html")

    errors = validate_project_input(request.form)
    if errors:
        for message in errors:
            flash(message, "danger")
        return render_template("create_project.html", form=request.form)

    project_id = create_project(session["user_id"], request.form)
    if not project_id:
        flash(
            "Something went wrong while creating your project. "
            "Please make sure the database is running and try again.",
            "danger",
        )
        return render_template("create_project.html", form=request.form)

    flash("Project posted successfully.", "success")
    return redirect(url_for("client.my_projects"))


@client_bp.route("/projects/<project_id>")
@login_required
@role_required("CLIENT")
def project_detail(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    if str(project["client_id"]) != session["user_id"]:
        abort(403)
    return render_template("project_detail.html", project=project, is_owner=True,
                           application_counts=counts_for_project(project_id))


@client_bp.route("/projects/<project_id>/edit", methods=["GET", "POST"])
@login_required
@role_required("CLIENT")
def edit_project(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    if str(project["client_id"]) != session["user_id"]:
        abort(403)

    if request.method == "GET":
        return render_template("edit_project.html", project=project)

    errors = validate_project_input(request.form)
    if errors:
        for message in errors:
            flash(message, "danger")
        return render_template("edit_project.html", project=project, form=request.form)

    success = update_project(project_id, session["user_id"], request.form)
    if not success:
        # Ownership is re-checked inside update_project too - if it fails
        # here despite the check above, something changed concurrently.
        abort(403)

    flash("Project updated successfully.", "success")
    return redirect(url_for("client.project_detail", project_id=project_id))


@client_bp.route("/projects/<project_id>/delete", methods=["POST"])
@login_required
@role_required("CLIENT")
def delete_project_route(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    if str(project["client_id"]) != session["user_id"]:
        abort(403)

    delete_project(project_id, session["user_id"])
    flash("Project deleted.", "success")
    return redirect(url_for("client.my_projects"))


@client_bp.route("/projects/<project_id>/recommendations")
@login_required
@role_required("CLIENT", "ADMIN")
def project_recommendations(project_id):
    """
    Recommended freelancers for ONE project (Phase 9).
    Allowed: the client who owns the project, or an admin.
    404 = invalid/unknown project id, 403 = someone else's project.
    """
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    is_admin = session.get("role") == "ADMIN"
    if not is_admin and str(project["client_id"]) != session["user_id"]:
        abort(403)

    try:
        result = build_recommendations(project)
    except Exception:
        logger.exception("Recommendation generation failed for project %s", project_id)
        flash("Recommendations could not be generated right now. Please try again later.", "danger")
        return redirect(url_for("admin.dashboard" if is_admin else "client.project_detail",
                                **({} if is_admin else {"project_id": project_id})))

    recommendations = result["recommendations"]
    pagination = paginate(len(recommendations), parse_page_arg(request.args), RECOMMENDATIONS_PER_PAGE)
    start = (pagination["page"] - 1) * RECOMMENDATIONS_PER_PAGE
    return render_template(
        "client_recommendations.html",
        project=project,
        result=result,
        items=attach_client_explanations(recommendations[start:start + RECOMMENDATIONS_PER_PAGE],
                                         project, result["text_model_used"]),
        pagination=pagination,
        is_admin=is_admin,
    )
