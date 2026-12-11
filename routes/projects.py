"""
Public project search/browse routes (Phase 6).
Any logged-in user can browse OPEN projects. Only CLIENT-owned write
actions live in routes/client.py.
"""

from flask import Blueprint, render_template, request, abort, session

from utils.authz import login_required
from utils.pagination import paginate, parse_page_arg
from services.project_service import search_projects, get_project_by_id
from services.application_service import get_application_for

projects_bp = Blueprint("projects", __name__, url_prefix="/projects")

PER_PAGE = 20


@projects_bp.route("/")
@login_required
def browse():
    filters = {
        "keyword": request.args.get("keyword", ""),
        "category": request.args.get("category", ""),
        "skills": request.args.get("skills", ""),
        "min_budget": request.args.get("min_budget", ""),
        "max_budget": request.args.get("max_budget", ""),
        "budget_type": request.args.get("budget_type", ""),
        "experience_level": request.args.get("experience_level", ""),
        "location": request.args.get("location", ""),
    }
    page = parse_page_arg(request.args)

    try:
        results, total = search_projects(filters, page=page, per_page=PER_PAGE)
    except (ValueError, TypeError):
        results, total = [], 0

    pagination = paginate(total, page, PER_PAGE)

    return render_template(
        "projects.html",
        projects=results,
        filters=filters,
        pagination=pagination,
    )


@projects_bp.route("/<project_id>")
@login_required
def view(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    # Phase 12: a freelancer sees Apply / "View my application"; an admin gets a read-only applications link.
    my_application = None
    if session.get("role") == "FREELANCER":
        my_application = get_application_for(project_id, session["user_id"])
    return render_template("project_detail.html", project=project, is_owner=False,
                           my_application=my_application, is_admin=session.get("role") == "ADMIN")

