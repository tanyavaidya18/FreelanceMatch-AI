"""
Real Upwork job browse routes (Phase 6).
READ-ONLY against `api_jobs` - see services/job_service.py for the
no-write guarantee. Nothing here re-imports or modifies the dataset.
"""

from flask import Blueprint, render_template, request, abort

from utils.authz import login_required
from utils.pagination import paginate, parse_page_arg
from services.job_service import search_jobs, get_job_by_id

jobs_bp = Blueprint("jobs", __name__, url_prefix="/jobs")

PER_PAGE = 20


@jobs_bp.route("/")
@login_required
def browse():
    filters = {
        "keyword": request.args.get("keyword", ""),
        "country": request.args.get("country", ""),
        "job_type": request.args.get("job_type", ""),
        "min_budget": request.args.get("min_budget", ""),
        "max_budget": request.args.get("max_budget", ""),
    }
    page = parse_page_arg(request.args)

    try:
        results, total = search_jobs(filters, page=page, per_page=PER_PAGE)
    except (ValueError, TypeError):
        results, total = [], 0

    pagination = paginate(total, page, PER_PAGE)

    return render_template(
        "jobs.html",
        jobs=results,
        filters=filters,
        pagination=pagination,
    )


@jobs_bp.route("/<job_id>")
@login_required
def detail(job_id):
    job = get_job_by_id(job_id)
    if job is None:
        abort(404)
    return render_template("job_detail.html", job=job)
