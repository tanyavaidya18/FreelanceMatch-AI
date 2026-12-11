"""
Application & hiring workflow routes (Phase 12).

  Freelancer   GET/POST /applications/apply/<project_id>   apply with a proposal
               GET      /applications/mine                 my applications (+ status filter)
               POST     /applications/<id>/withdraw        withdraw my own application
  Client       GET      /applications/received             applications on all my projects
               GET      /applications/project/<id>         applications on one of my projects (or admin)
               POST     /applications/<id>/status          shortlist / accept / reject
  Everyone     GET      /applications/<id>                 details - the freelancer who sent it, the
                                                           client who owns the project, or an admin

Authorization rules
  * The freelancer is ALWAYS taken from the session, never from the form or URL.
  * Unknown / malformed ids -> 404.  Someone else's application or project -> 403.
  * Admins may view but not change (same read-only role as the earlier phases).
  * Only a whitelisted status can ever be requested, and the service validates the transition again.
"""

from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for

from services import application_service as svc
from services.project_service import get_project_by_id
from utils.authz import login_required, role_required
from utils.pagination import paginate, parse_page_arg

applications_bp = Blueprint("applications", __name__, url_prefix="/applications")

PER_PAGE = 10


def _status_filter():
    return svc.normalize_status(request.args.get("status"))


def _query_args(**extra):
    args = {k: v for k, v in extra.items() if v}
    return args


# ---------------------------------------------------------------------------
# Freelancer
# ---------------------------------------------------------------------------
@applications_bp.route("/apply/<project_id>", methods=["GET", "POST"])
@login_required
@role_required("FREELANCER")
def apply(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)

    existing = svc.get_application_for(project_id, session["user_id"])
    if existing is not None:
        flash("You have already applied to this project.", "warning")
        return redirect(url_for("applications.detail", application_id=existing["_id"]))
    if project.get("status") != "OPEN":
        flash("This project is no longer open for applications.", "warning")
        return redirect(url_for("projects.view", project_id=project_id))

    if request.method == "GET":
        form = {}
        draft_id = request.args.get("draft")
        if draft_id:                                  # Phase 19: pre-fill (never submit) from the user's OWN saved draft
            try:
                from services.assistant_service import get_draft_text
                text = get_draft_text(session["user_id"], draft_id)
                if text:
                    form = {"proposal": text}
                    flash("Your saved draft was added to the proposal. Review and edit it before submitting.", "info")
            except Exception:
                pass
        return render_template("application_form.html", project=project, form=form)

    errors, cleaned = svc.validate_application_input(request.form)
    if errors:
        for message in errors:
            flash(message, "danger")
        return render_template("application_form.html", project=project, form=request.form), 400

    try:
        application_id = svc.create_application(session["user_id"], project_id, cleaned)
    except svc.DuplicateApplicationError as exc:
        flash(exc.message, "warning")
        if exc.application_id:
            return redirect(url_for("applications.detail", application_id=exc.application_id))
        return redirect(url_for("applications.mine"))
    except svc.ProjectNotOpenError as exc:
        flash(exc.message, "warning")
        return redirect(url_for("projects.view", project_id=project_id))
    except svc.ProjectNotFoundError:
        abort(404)

    flash("Your application has been submitted.", "success")
    return redirect(url_for("applications.detail", application_id=application_id))


@applications_bp.route("/mine")
@login_required
@role_required("FREELANCER")
def mine():
    status = _status_filter()
    page = parse_page_arg(request.args)
    counts = svc.counts_for_freelancer(session["user_id"])
    total = counts[status] if status else counts["ALL"]
    pagination = paginate(total, page, PER_PAGE)
    items, total = svc.list_for_freelancer(session["user_id"], status, pagination["page"], PER_PAGE)
    return render_template(
        "my_applications.html", items=items, counts=counts, status=status, statuses=svc.ALL_STATUSES,
        status_labels=svc.STATUS_LABELS, pagination=pagination, base_url_endpoint="applications.mine",
        query_args=_query_args(status=status),
    )


@applications_bp.route("/<application_id>/withdraw", methods=["POST"])
@login_required
@role_required("FREELANCER")
def withdraw(application_id):
    try:
        svc.withdraw_application(application_id, session["user_id"])
    except svc.ApplicationNotFoundError:
        abort(404)
    except svc.ApplicationForbiddenError:
        abort(403)
    except svc.InvalidStatusTransitionError as exc:
        flash(exc.message, "warning")
    else:
        flash("Your application has been withdrawn.", "success")
    return redirect(url_for("applications.detail", application_id=application_id))


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
@applications_bp.route("/received")
@login_required
@role_required("CLIENT")
def received():
    status = _status_filter()
    page = parse_page_arg(request.args)
    counts = svc.counts_for_client(session["user_id"])
    total = counts[status] if status else counts["ALL"]
    pagination = paginate(total, page, PER_PAGE)
    items, total = svc.list_for_client(session["user_id"], status, None, pagination["page"], PER_PAGE)
    return render_template(
        "received_applications.html", project=None, items=items, counts=counts, status=status,
        statuses=svc.ALL_STATUSES, status_labels=svc.STATUS_LABELS, pagination=pagination,
        base_url_endpoint="applications.received", query_args=_query_args(status=status), is_admin=False,
    )


@applications_bp.route("/project/<project_id>")
@login_required
@role_required("CLIENT", "ADMIN")
def for_project(project_id):
    project = get_project_by_id(project_id)
    if project is None:
        abort(404)
    is_admin = session.get("role") == "ADMIN"
    if not is_admin and str(project["client_id"]) != session["user_id"]:
        abort(403)

    status = _status_filter()
    page = parse_page_arg(request.args)
    counts = svc.counts_for_project(project_id)
    total = counts[status] if status else counts["ALL"]
    pagination = paginate(total, page, PER_PAGE)
    items, total = svc.list_for_project(project_id, status, pagination["page"], PER_PAGE)
    return render_template(
        "received_applications.html", project=project, items=items, counts=counts, status=status,
        statuses=svc.ALL_STATUSES, status_labels=svc.STATUS_LABELS, pagination=pagination,
        base_url_endpoint="applications.for_project",
        query_args=_query_args(project_id=project_id, status=status), is_admin=is_admin,
    )


@applications_bp.route("/<application_id>/status", methods=["POST"])
@login_required
@role_required("CLIENT")
def update_status(application_id):
    target = svc.normalize_status(request.form.get("status"))
    errors, note = svc.validate_note(request.form.get("note"))
    next_url = request.form.get("next")
    # Only ever redirect back inside this blueprint's own pages.
    back = next_url if next_url and next_url.startswith("/applications/") and not next_url.startswith("//") \
        else url_for("applications.detail", application_id=application_id)

    if target is None:
        flash("That is not a valid status.", "danger")
        return redirect(back)
    if errors:
        for message in errors:
            flash(message, "danger")
        return redirect(back)

    try:
        updated = svc.change_status(application_id, target, session["user_id"], "CLIENT", note)
    except svc.ApplicationNotFoundError:
        abort(404)
    except svc.ApplicationForbiddenError:
        abort(403)
    except svc.InvalidStatusTransitionError as exc:
        flash(exc.message, "warning")
    else:
        flash(f"Application marked as {updated['status_label'].lower()}.", "success")
    return redirect(back)


# ---------------------------------------------------------------------------
# Shared detail page
# ---------------------------------------------------------------------------
@applications_bp.route("/<application_id>")
@login_required
def detail(application_id):
    application = svc.get_application(application_id)
    if application is None:
        abort(404)
    role = session.get("role")
    if not svc.user_can_view(application, session["user_id"], role):
        abort(403)
    item = svc.get_application_detail(application_id)
    return render_template("application_detail.html", item=item, role=role)
