"""Resume analyzer routes (Phase 15). FREELANCER only; every query is filtered by the session user."""

import logging

from flask import Blueprint, flash, jsonify, redirect, render_template, request, session, url_for

from ml.resume_parser import ResumeError
from services import resume_service as rs
from utils.audit import audit, log_activity
from utils.authz import login_required, role_required
from utils.common import clean_str, clean_text
from utils.limiter import rate_limit
from utils.uploads import UploadError, allow_uploads

logger = logging.getLogger(__name__)
resume_bp = Blueprint("resume", __name__, url_prefix="/resume")


def _current():
    return rs.get_resume(session["user_id"])


@resume_bp.route("/")
@login_required
@role_required("FREELANCER")
def index():
    resume = _current()
    missing, demand = (rs.missing_skills(resume) if resume else ([], None))
    return render_template("resume_index.html", resume=resume, missing=missing, demand=demand,
                           tips=rs.improvement_tips(resume) if resume else [])


@resume_bp.route("/upload", methods=["POST"])
@login_required
@role_required("FREELANCER")
@allow_uploads
@rate_limit("resume_upload", 10, 600)
def upload():
    try:
        row = rs.upload_resume(session["user_id"], request.files.get("resume"))
    except (UploadError, ResumeError) as exc:
        flash(exc.message, "danger")
        return redirect(url_for("resume.index"))
    audit("resume.upload", target_type="resume", target_id=row["_id"], meta={"replaced": row["replaced"]})
    log_activity(session["user_id"], "resume.upload", "resume", row["_id"])
    flash("Resume analysed. Review the extracted details before adding them to your profile.", "success")
    return redirect(url_for("resume.index"))


@resume_bp.route("/review", methods=["GET", "POST"])
@login_required
@role_required("FREELANCER")
def review():
    resume = _current()
    if not resume:
        flash("Upload a resume first.", "warning")
        return redirect(url_for("resume.index"))
    if request.method == "POST":
        result = rs.apply_review(session["user_id"], request.form.getlist("skills"),
                                 request.form.get("extra_skills", ""), request.form.get("years"))
        if result is None:
            flash("Your freelancer profile could not be found.", "danger")
            return redirect(url_for("resume.index"))
        audit("resume.review_merge", target_type="resume", target_id=resume["_id"], meta={"added": len(result["added"])})
        bits = [f"{len(result['added'])} skill(s) added"] + (["experience updated"] if result["years_updated"] else [])
        flash("Profile updated: " + ", ".join(bits) + ".", "success")
        return redirect(url_for("freelancer.profile"))
    return render_template("resume_review.html", resume=resume, defaults=rs.review_defaults(resume))


@resume_bp.route("/preview")
@login_required
@role_required("FREELANCER")
def preview():
    resume = _current()
    if not resume:
        flash("Upload a resume first.", "warning")
        return redirect(url_for("resume.index"))
    return render_template("resume_preview.html", resume=resume)


@resume_bp.route("/delete", methods=["POST"])
@login_required
@role_required("FREELANCER")
def delete():
    if rs.delete_resume(session["user_id"]):
        audit("resume.delete", target_type="resume")
        flash("Resume deleted (file and extracted data).", "success")
    else:
        flash("There is no resume to delete.", "info")
    return redirect(url_for("resume.index"))


@resume_bp.route("/recommendations")
@login_required
@role_required("FREELANCER")
@rate_limit("resume_recs", 30, 60)
def recommendations():
    resume = _current()
    if not resume:
        flash("Upload a resume first.", "warning")
        return redirect(url_for("resume.index"))
    return render_template("resume_recommendations.html", resume=resume, recs=rs.recommend_jobs(resume))


@resume_bp.route("/compare", methods=["GET", "POST"])
@login_required
@role_required("FREELANCER")
@rate_limit("resume_compare", 30, 60)
def compare():
    resume = _current()
    if not resume:
        flash("Upload a resume first.", "warning")
        return redirect(url_for("resume.index"))
    source = request.values.get("source") or ("project" if request.values.get("project_id") else
                                               "job" if request.values.get("job_id") else "text")
    ref = clean_str(request.values.get("project_id") or request.values.get("job_id") or "", 40)
    pasted = clean_text(request.values.get("text") or "", 8000)
    result, searched = None, False
    if request.method == "POST" or ref:
        searched = True
        source = source if source in ("project", "job", "text") else "text"
        result = rs.compare(resume, source, ref, pasted)
        if result is None:
            flash("Could not compare: the job was not found or the pasted text is too short (min. 20 characters).", "warning")
    wants_json = request.method == "POST" and request.is_json
    if wants_json:
        return jsonify(ok=result is not None, result=result)
    return render_template("resume_compare.html", resume=resume, result=result, searched=searched, source=source,
                           ref=ref, pasted=pasted, projects=rs.open_projects())
