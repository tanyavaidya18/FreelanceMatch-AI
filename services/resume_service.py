"""
AI Resume Analyzer service (Phase 15).

One resume per freelancer (uploading again replaces the old one: its file and row are deleted). Every function
takes the SESSION user's id and filters by it, so nobody can read or change someone else's resume.

Flow:  upload -> extract text -> parse (ml/resume_parser) -> completeness -> REVIEW by the freelancer ->
       only the ticked/edited skills and years are merged ADDITIVELY into their `freelancers` profile.
Nothing is copied into the profile automatically.
"""

import logging
import re

from ml.preprocessing import clean_text as ml_clean, tokenize
from ml.resume_parser import ResumeError, completeness, extract_text, parse_resume
from ml.skill_extractor import extract_skills
from services import skillgap_service as sg
from utils.common import clean_float, clean_str, split_list, to_oid, utcnow
from utils.db import get_db
from utils.uploads import UploadError, delete_file, read_file_bytes, save_upload

logger = logging.getLogger(__name__)

MAX_PROFILE_SKILLS = 60


def get_resume(user_id):
    oid = to_oid(user_id)
    return get_db().resumes.find_one({"user_id": oid}) if oid else None


def _remove(resume):
    file_doc = get_db().files.find_one({"_id": resume.get("file_id")})
    if file_doc:
        delete_file(file_doc)
    get_db().resumes.delete_one({"_id": resume["_id"]})


def upload_resume(user_id, file_storage):
    """Validate + store + parse. Raises UploadError / ResumeError with user-safe messages. Returns the resume row."""
    uid = to_oid(user_id)
    file_doc = save_upload(file_storage, "resume", uid, {"type": "resume", "id": str(uid)})
    try:
        text = extract_text(read_file_bytes(file_doc), file_doc["extension"])
        parsed = parse_resume(text)
        score = completeness(parsed)
    except Exception:
        delete_file(file_doc)                                # nothing readable: do not keep the file
        raise
    old = get_resume(uid)
    if old:
        _remove(old)                                         # replacement: old file and row are removed
    row = {"user_id": uid, "file_id": file_doc["_id"], "original_name": file_doc["original_name"],
           "extension": file_doc["extension"], "size": file_doc["size"], "text": text, "parsed": parsed,
           "completeness": score, "status": "UPLOADED", "uploaded_at": utcnow(), "replaced": bool(old)}
    row["_id"] = get_db().resumes.insert_one(row).inserted_id
    return row


def delete_resume(user_id):
    resume = get_resume(user_id)
    if not resume:
        return False
    _remove(resume)
    return True


# ---------------------------------------------------------------------------
# Review-before-update
# ---------------------------------------------------------------------------
def review_defaults(resume):
    parsed = resume.get("parsed") or {}
    profile = get_db().freelancers.find_one({"user_id": resume["user_id"]}) or {}
    have = sg.canonical_map(profile.get("skills") or [])
    skills = [{"name": s, "already": s.lower() in have} for s in parsed.get("skills", [])]
    return {"skills": skills, "years": (parsed.get("experience") or {}).get("years") or 0,
            "profile_years": profile.get("experience_years") or 0, "title": profile.get("professional_title") or ""}


def apply_review(user_id, ticked_skills, extra_skills="", years=None):
    """
    Merge reviewed data into the freelancer profile ADDITIVELY: skills are added (never removed, de-duplicated by
    canonical name), experience_years only ever goes UP. `ticked_skills` are restricted to the skills that were
    extracted from this resume; `extra_skills` are skills the user typed in themselves.
    """
    resume = get_resume(user_id)
    if not resume:
        return None
    allowed = {s.lower(): s for s in (resume.get("parsed") or {}).get("skills", [])}
    chosen = [allowed[s.lower()] for s in split_list(list(ticked_skills or []), max_items=MAX_PROFILE_SKILLS)
              if s.lower() in allowed]
    chosen += split_list(extra_skills or "", max_items=20)
    db = get_db()
    profile = db.freelancers.find_one({"user_id": resume["user_id"]})
    if profile is None:
        return None
    existing = list(profile.get("skills") or [])
    have = sg.canonical_map(existing)
    added = []
    for skill in chosen:
        mapped = sg.canonical_map([skill])
        key, display = next(iter(mapped.items())) if mapped else (skill.lower(), skill)
        if key not in have and len(existing) + len(added) < MAX_PROFILE_SKILLS:
            have[key] = display
            added.append(display)
    update = {"updated_at": utcnow()}
    if added:
        update["skills"] = existing + added
    years_value = clean_float(years, 0, 60, None) if years not in (None, "") else None
    years_changed = False
    if years_value is not None and years_value > float(profile.get("experience_years") or 0):
        update["experience_years"] = years_value
        years_changed = True
    db.freelancers.update_one({"user_id": resume["user_id"]}, {"$set": update})
    db.resumes.update_one({"_id": resume["_id"]}, {"$set": {"status": "REVIEWED", "reviewed_at": utcnow(),
                                                            "applied_skills": added}})
    return {"added": added, "years_updated": years_changed, "years": years_value}


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------
def missing_skills(resume, limit=10):
    """Most demanded skills (real postings) that the resume does not mention."""
    have = sg.canonical_map((resume.get("parsed") or {}).get("skills", []))
    demand = sg.demand_stats()
    out = [s for s in demand["skills"] if s["skill"].lower() not in have][:limit]
    return out, demand


def improvement_tips(resume):
    tips = list((resume.get("completeness") or {}).get("tips") or [])
    parsed = resume.get("parsed") or {}
    if parsed.get("word_count", 0) < 150:
        tips.append("The resume is very short; describe what you built and the results you achieved.")
    if not re.search(r"\d", " ".join((parsed.get("experience") or {}).get("entries", []) + parsed.get("projects", []))):
        tips.append("Quantify your work (numbers, users, percentages) where you honestly can.")
    return tips


def _resume_text_for_model(resume):
    return " ".join(tokenize(ml_clean(resume.get("text", "")[:20000])))


def recommend_jobs(resume, k=8):
    """
    Jobs for the resume. -> {platform:[...], dataset:[...], warnings:[...]}
    platform: open projects ranked by canonical skill overlap with the resume (bounded to 500 projects).
    dataset:  real postings by TF-IDF similarity of the resume text; skipped (with a note) if the model is missing.
    """
    db = get_db()
    skills = (resume.get("parsed") or {}).get("skills", [])
    warnings, platform, dataset = [], [], []
    for project in db.projects.find({"status": "OPEN"}, {"title": 1, "required_skills": 1, "category": 1}).limit(500):
        required = project.get("required_skills") or []
        if not required:
            continue
        gap = sg.analyze_gap(skills, required)
        if gap["matching"]:
            platform.append({"id": str(project["_id"]), "title": project.get("title"), "percent": gap["match_percent"],
                             "matching": gap["matching"], "missing": gap["missing"]})
    platform.sort(key=lambda r: -r["percent"])
    try:
        from ml.model_utils import get_model
        from ml.similarity import similar_to_text
        model = get_model()
        neighbours = similar_to_text(model, _resume_text_for_model(resume), k=k)
        ids = [oid for oid in (to_oid(n.job_id) for n in neighbours) if oid]
        titles = {str(d["_id"]): d for d in db.api_jobs.find({"_id": {"$in": ids}}, {"title": 1, "location": 1})}
        for n in neighbours:
            doc = titles.get(str(n.job_id))
            if doc:
                dataset.append({"id": str(n.job_id), "title": doc.get("title"), "similarity": round(float(n.score) * 100, 1)})
    except Exception as exc:                                   # model not trained, scikit-learn missing ...
        logger.info("Dataset recommendations unavailable: %s", exc)
        warnings.append("Dataset job recommendations need the trained TF-IDF model (python ml/train_model.py); "
                        "platform projects are matched by skills only.")
    return {"platform": platform[:k], "dataset": dataset, "warnings": warnings}


# ---------------------------------------------------------------------------
# Compare with a job description
# ---------------------------------------------------------------------------
def _job_source(kind, ref, text):
    db = get_db()
    if kind == "project":
        oid = to_oid(ref)
        doc = db.projects.find_one({"_id": oid}) if oid else None
        if not doc:
            return None
        return {"title": doc.get("title"), "text": f"{doc.get('title', '')}. {doc.get('description', '')}",
                "skills": list(doc.get("required_skills") or [])}
    if kind == "job":
        oid = to_oid(ref)
        doc = db.api_jobs.find_one({"_id": oid}, {"title": 1, "description": 1}) if oid else None   # read-only
        if not doc:
            return None
        return {"title": doc.get("title"), "text": f"{doc.get('title', '')}. {str(doc.get('description', ''))[:6000]}",
                "skills": []}
    pasted = text or ""
    return {"title": "Pasted job description", "text": pasted, "skills": []} if len(pasted.strip()) >= 20 else None


COMPARE_WEIGHTS = {"skills": 0.7, "keywords": 0.3}


def compare(resume, kind, ref=None, text=None):
    """
    Compatibility of the resume with one job description.
    compatibility = 70% skills (required skills found in the resume / required skills) + 30% keyword overlap
    (share of the job's distinctive words that also appear in the resume). If the job names no recognisable skill,
    only the keyword part is used. -> dict or None when the job cannot be found / is too short.
    """
    job = _job_source(kind, ref, clean_str(text, 8000) if text else "")
    if job is None:
        return None
    job_text = ml_clean(job["text"])
    required = job["skills"] or extract_skills(job_text)
    gap = sg.analyze_gap((resume.get("parsed") or {}).get("skills", []), required)
    job_words = {t for t in tokenize(job_text) if len(t) >= 4}
    resume_words = set(tokenize(ml_clean(resume.get("text", ""))))
    shared = sorted(job_words & resume_words)
    keyword = round(len(shared) / len(job_words) * 100, 1) if job_words else None
    parts = []
    if not gap["empty"]:
        parts.append(("skills", gap["match_percent"]))
    if keyword is not None:
        parts.append(("keywords", keyword))
    if not parts:
        return None
    total_w = sum(COMPARE_WEIGHTS[k] for k, _ in parts)
    percent = round(sum(COMPARE_WEIGHTS[k] * v for k, v in parts) / total_w, 1)
    explanation = []
    if not gap["empty"]:
        explanation.append(f"{len(gap['matching'])} of {gap['required_count']} skills the job asks for appear in your resume.")
        if gap["missing"]:
            explanation.append("Not found in your resume: " + ", ".join(gap["missing"]) + ".")
    else:
        explanation.append("No recognisable skills were found in the job text, so only keyword overlap is used.")
    if keyword is not None:
        explanation.append(f"{len(shared)} of {len(job_words)} distinctive job words also appear in your resume ({keyword}%).")
    return {"title": job["title"], "percent": percent, "skills": gap, "keyword_percent": keyword,
            "shared_keywords": shared[:25], "explanation": explanation,
            "formula": "compatibility = 70% x skills match + 30% x keyword overlap (re-scaled when a part is unavailable)"}


def open_projects(limit=50):
    return list(get_db().projects.find({"status": "OPEN"}, {"title": 1}).sort("created_at", -1).limit(limit))
