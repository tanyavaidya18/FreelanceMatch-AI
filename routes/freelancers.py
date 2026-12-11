"""
Public freelancer browse/view routes (Phase 6).
Any logged-in user can browse freelancers. Only publicly-safe fields are
ever exposed here - see services/freelancer_service.get_public_freelancer_profile.
"""

from flask import Blueprint, render_template, request, abort

from utils.authz import login_required
from utils.pagination import paginate, parse_page_arg
from services.freelancer_service import search_freelancers, get_public_freelancer_profile

freelancers_bp = Blueprint("freelancers", __name__, url_prefix="/freelancers")

PER_PAGE = 20


@freelancers_bp.route("/")
@login_required
def browse():
    filters = {
        "keyword": request.args.get("keyword", ""),
        "skill": request.args.get("skill", ""),
        "category": request.args.get("category", ""),
        "location": request.args.get("location", ""),
        "min_experience": request.args.get("min_experience", ""),
        "max_hourly_rate": request.args.get("max_hourly_rate", ""),
        "availability": request.args.get("availability", ""),
        "availability_status": request.args.get("availability_status", ""),
    }
    page = parse_page_arg(request.args)

    try:
        results, total = search_freelancers(filters, page=page, per_page=PER_PAGE)
    except (ValueError, TypeError):
        results, total = [], 0

    pagination = paginate(total, page, PER_PAGE)

    return render_template(
        "freelancers.html",
        freelancers=results,
        filters=filters,
        pagination=pagination,
    )


@freelancers_bp.route("/<user_id>")
@login_required
def public_profile(user_id):
    profile = get_public_freelancer_profile(user_id)
    if profile is None:
        abort(404)
    from routes.reviews import account_actions
    from services.review_service import received
    return render_template("freelancer_public_profile.html", profile=profile, reviews=received(user_id, 20),
                           actions=account_actions())
