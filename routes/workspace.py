"""
Project workspace (Phase 22), prefix /workspace. Only the contract's client and freelancer (and admins, read-only)
may open /workspace/<project_id> or any sub-route: others 403, unknown project 404. Business rules and the
transition tables live in services/workspace_service.py and docs/PHASE_21_22.md.

  GET  /workspace/                                  workspace.index
  GET  /workspace/<pid>                             workspace.detail
  POST /workspace/<pid>/agreement                   workspace.agreement          freelancer confirms the work agreement
  POST /workspace/<pid>/milestones                  workspace.milestone_create   client
  GET|POST /workspace/<pid>/milestones/<mid>/edit   workspace.milestone_edit     client
  POST /workspace/<pid>/milestones/<mid>/delete     workspace.milestone_delete   client
  POST /workspace/<pid>/milestones/<mid>/<action>   workspace.milestone_action   start|submit (freelancer) approve|revise (client)
  POST /workspace/<pid>/tasks                       workspace.task_create
  GET|POST /workspace/<pid>/tasks/<tid>/edit        workspace.task_edit
  POST /workspace/<pid>/tasks/<tid>/delete          workspace.task_delete
  POST /workspace/<pid>/tasks/<tid>/move            workspace.task_move          JSON {status} (or form fallback)
  POST /workspace/<pid>/complete | /cancel          workspace.complete / workspace.cancel
"""

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, session, url_for

from services import workspace_service as ws
from utils.authz import login_required
from utils.common import json_error, to_oid
from utils.limiter import rate_limit
from utils.uploads import UploadError, allow_uploads, save_upload

workspace_bp = Blueprint("workspace", __name__, url_prefix="/workspace")


def _u():
    return session["user_id"], session.get("role")


def _fail(exc, pid):
    """Answer a WorkspaceError: 403/404 abort, anything else flashes and returns to the workspace."""
    if exc.status in (403, 404):
        abort(exc.status)
    flash(exc.message, "danger")
    return redirect(url_for("workspace.detail", project_id=pid))


@workspace_bp.route("/")
@login_required
def index():
    uid, role = _u()
    status = request.args.get("status", "")
    return render_template("workspace_index.html", contracts=ws.list_contracts(uid, role, status), status=status,
                           role=role)


@workspace_bp.route("/<project_id>")
@login_required
def detail(project_id):
    uid, role = _u()
    try:
        contract, viewer = ws.get_contract_for(project_id, uid, role)
    except ws.WorkspaceError as exc:
        abort(exc.status)
    contract = ws.sync_status(contract["project_id"]) or contract
    return render_template("workspace_detail.html", w=ws.build_workspace(contract, viewer))


@workspace_bp.route("/<project_id>/agreement", methods=["POST"])
@login_required
def agreement(project_id):
    uid, role = _u()
    try:
        ws.accept_agreement(project_id, uid, role)
        flash("Work agreement confirmed. You can now submit work.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id))


@workspace_bp.route("/<project_id>/milestones", methods=["POST"])
@login_required
def milestone_create(project_id):
    uid, role = _u()
    try:
        ws.create_milestone(project_id, uid, request.form, role)
        flash("Milestone added.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#milestones")


@workspace_bp.route("/<project_id>/milestones/<milestone_id>/edit", methods=["GET", "POST"])
@login_required
def milestone_edit(project_id, milestone_id):
    uid, role = _u()
    try:
        contract, viewer = ws.get_contract_for(project_id, uid, role, write=True)
        milestone = ws._milestone(contract, milestone_id)
        if viewer != "CLIENT":
            abort(403)
        if request.method == "POST":
            ws.update_milestone(project_id, milestone_id, uid, request.form, role)
            flash("Milestone updated.", "success")
            return redirect(url_for("workspace.detail", project_id=project_id) + "#milestones")
    except ws.WorkspaceError as exc:
        if exc.status in (403, 404):
            abort(exc.status)
        flash(exc.message, "danger")
        if request.method == "POST":
            return render_template("workspace_milestone_form.html", contract=contract, m=dict(milestone, **request.form.to_dict())), 400
    return render_template("workspace_milestone_form.html", contract=contract, m=milestone)


@workspace_bp.route("/<project_id>/milestones/<milestone_id>/delete", methods=["POST"])
@login_required
def milestone_delete(project_id, milestone_id):
    uid, role = _u()
    try:
        ws.delete_milestone(project_id, milestone_id, uid, role)
        flash("Milestone deleted.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#milestones")


@workspace_bp.route("/<project_id>/milestones/<milestone_id>/<action>", methods=["POST"])
@login_required
@allow_uploads
def milestone_action(project_id, milestone_id, action):
    uid, role = _u()
    if action not in ("start", "submit", "approve", "revise"):
        abort(404)
    file_doc = None
    try:
        # authorise before storing any file: the same checks run again inside the service
        contract, viewer = ws.get_contract_for(project_id, uid, role, write=True)
        upload = request.files.get("file")
        if action == "submit" and upload and upload.filename:
            ws._milestone(contract, milestone_id)
            if viewer == "FREELANCER":
                try:
                    file_doc = save_upload(upload, "submission", to_oid(uid), {"type": "project", "id": str(contract["project_id"])})
                except UploadError as exc:
                    raise ws.WorkspaceError(exc.message)
        ws.act_on_milestone(project_id, milestone_id, uid, action, request.form.get("note", ""), file_doc, role)
        flash({"start": "Milestone started.", "submit": "Work submitted for review.", "approve": "Milestone approved.",
               "revise": "Revision requested."}[action], "success")
    except ws.WorkspaceError as exc:
        if file_doc:
            from utils.uploads import delete_file
            delete_file(file_doc)
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#milestones")


@workspace_bp.route("/<project_id>/tasks", methods=["POST"])
@login_required
def task_create(project_id):
    uid, role = _u()
    try:
        ws.create_task(project_id, uid, request.form, role)
        flash("Task added.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#tasks")


@workspace_bp.route("/<project_id>/tasks/<task_id>/edit", methods=["GET", "POST"])
@login_required
def task_edit(project_id, task_id):
    uid, role = _u()
    try:
        contract, viewer = ws.get_contract_for(project_id, uid, role, write=True)
        task = ws._task(contract, task_id)
        if request.method == "POST":
            ws.update_task(project_id, task_id, uid, request.form, role)
            flash("Task updated.", "success")
            return redirect(url_for("workspace.detail", project_id=project_id) + "#tasks")
    except ws.WorkspaceError as exc:
        if exc.status in (403, 404):
            abort(exc.status)
        flash(exc.message, "danger")
        if request.method == "POST":
            return render_template("workspace_task_form.html", contract=contract, t=dict(task, **request.form.to_dict())), 400
    return render_template("workspace_task_form.html", contract=contract, t=task)


@workspace_bp.route("/<project_id>/tasks/<task_id>/delete", methods=["POST"])
@login_required
def task_delete(project_id, task_id):
    uid, role = _u()
    try:
        ws.delete_task(project_id, task_id, uid, role)
        flash("Task deleted.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#tasks")


@workspace_bp.route("/<project_id>/tasks/<task_id>/move", methods=["POST"])
@login_required
@rate_limit("task_move", 120, 60)
def task_move(project_id, task_id):
    uid, role = _u()
    payload = request.get_json(silent=True) if request.is_json else request.form
    status = payload.get("status", "") if hasattr(payload, "get") else ""
    try:
        new_status = ws.move_task(project_id, task_id, uid, status, role)
    except ws.WorkspaceError as exc:
        if request.is_json:
            return json_error(exc.message, exc.status)
        return _fail(exc, project_id)
    if request.is_json:
        return jsonify(ok=True, status=new_status)
    return redirect(url_for("workspace.detail", project_id=project_id) + "#tasks")


@workspace_bp.route("/<project_id>/complete", methods=["POST"])
@login_required
def complete(project_id):
    uid, role = _u()
    try:
        ws.complete_project(project_id, uid, role)
        flash("Project marked as completed. You can now review each other.", "success")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id))


@workspace_bp.route("/<project_id>/cancel", methods=["POST"])
@login_required
def cancel(project_id):
    uid, role = _u()
    try:
        ws.cancel_project(project_id, uid, request.form.get("reason", ""), role)
        flash("Project cancelled.", "info")
    except ws.WorkspaceError as exc:
        return _fail(exc, project_id)
    return redirect(url_for("workspace.detail", project_id=project_id))
