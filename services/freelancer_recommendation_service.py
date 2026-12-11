"""
Freelancer -> Project recommendation service (Phase 10).

The mirror image of Phase 9: given a FREELANCER, rank the projects that fit them.
Two sources are supported, shown on separate tabs:

  * "projects" - OPEN projects posted by clients on this platform (the `projects`
                 collection). Results are saved in the `recommendations` collection.
  * "jobs"     - REAL Upwork postings from the dataset (`api_jobs` / `ml_processed_jobs`).
                 Computed on the fly (read-only); not stored.

HOW A PROJECT IS SCORED  (five signals, each 0-1)
-------------------------------------------------
  skills      45 %  how many of the project's required skills the freelancer has
  text        30 %  TF-IDF cosine similarity, profile text vs project title+description
                    (re-uses the Phase 8 saved model - nothing is trained here)
  experience  10 %  freelancer's years vs the project's experience level
  budget      10 %  freelancer's hourly rate vs the project's HOURLY budget (USD/h);
                    fixed-price budgets are never compared with an hourly rate
  category     5 %  word overlap between the freelancer's category and the project's

    overall = sum(weight_i * score_i) / sum(weight_i)     over the AVAILABLE signals

A signal that cannot be computed (blank optional field, incomparable units, no model)
is left out and the others are re-scaled - a missing field is never a zero.

WHY THESE WEIGHTS?  The spec suggested 40/35/10/10/5. Two points moved from text to
skills (45/30) for the same reason as Phase 9: skills are stated explicitly, while TF-IDF
only matches shared words and Phase 8 measured low typical similarities. Experience,
budget and category keep the suggested 10/10/5 (they are coarse or negotiable).
These are DESIGN CHOICES, not values learned from data - there are no hiring outcomes yet.

WHAT IS RE-USED FROM PHASE 9 (services/recommendation_service.py)
-----------------------------------------------------------------
skill matching (with spelling normalisation), experience score, budget score, the
relevance gates, the weighted-average combiner, text scaling and the model loader.

PRIVACY: project documents are loaded WITHOUT `client_id`, and recommendations only
copy a whitelist of public project fields, so no client information can leak.

SAFETY: this module never writes to users, freelancers, clients, projects, applications
or api_jobs. The only collection it writes to is `recommendations`, and only
`freelancer_to_project` documents - Phase 9's `client_to_freelancer` documents are
never replaced or removed.
"""

import html
import logging
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId

import services.recommendation_service as rs
from ml.preprocessing import clean_text, split_description, tokenize
from ml.profile_text import prepare_profile_text

logger = logging.getLogger(__name__)

ALGORITHM_VERSION = "1.0"
RECOMMENDATION_TYPE = "freelancer_to_project"

WEIGHTS = {"skills": 0.45, "text": 0.30, "experience": 0.10, "budget": 0.10, "category": 0.05}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "WEIGHTS must add up to 1"

MAX_CANDIDATES = 5000        # safety cap on projects scored per request
STORE_LIMIT = 100            # how many top project recommendations are saved per freelancer
JOB_CANDIDATE_POOL = 300     # real jobs: how many text-nearest postings are re-ranked
JOB_RESULT_LIMIT = 50        # real jobs: how many are shown (5 pages)
SUMMARY_CHARS = 220

# Only these project fields are ever loaded - `client_id` is deliberately NOT among them.
_PROJECT_FIELDS = {"title": 1, "description": 1, "required_skills": 1, "budget": 1, "budget_type": 1,
                   "experience_level": 1, "category": 1, "location": 1, "deadline": 1,
                   "status": 1, "created_at": 1}
_FREELANCER_FIELDS = {"user_id": 1, "professional_title": 1, "bio": 1, "skills": 1,
                      "experience_years": 1, "hourly_rate": 1, "location": 1,
                      "availability": 1, "category": 1, "portfolio": 1}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def summarize(text, limit=SUMMARY_CHARS):
    """One-paragraph preview: whitespace squeezed, cut at a word boundary."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:.") + "…"


def profile_is_ready(freelancer):
    """A profile needs at least some skills or text, otherwise there is nothing to match with."""
    return bool(prepare_profile_text(freelancer) or rs.canonical_skill_map((freelancer or {}).get("skills")))


# ---------------------------------------------------------------------------
# The five signals
# ---------------------------------------------------------------------------
def calculate_project_skill_match(freelancer, project):
    """Skill overlap (re-uses Phase 9): matched / required, with spelling normalisation."""
    return rs.calculate_skill_match(project, freelancer)


def batch_project_text_similarity(freelancer, projects, model):
    """
    Cosine similarity between ONE freelancer profile and MANY projects at once.
    Returns a list aligned with `projects` of {"similarity", "score"} dicts. Both are None
    (signal unavailable - not zero) when there is no model, the profile text is empty,
    none of its words are in the model's vocabulary, or the project text is empty/unknown.
    """
    results = [rs._text_result(None) for _ in projects]
    if model is None or not projects:
        return results
    profile = prepare_profile_text(freelancer)
    if not profile:
        return results
    query = model.transform(profile)
    if query.nnz == 0:
        return results

    from ml.similarity import cosine_scores          # imported here to keep app start-up light
    texts = [rs.project_text(p) for p in projects]
    positions = [i for i, t in enumerate(texts) if t]
    if not positions:
        return results
    matrix = model.transform([texts[i] for i in positions])
    similarities = cosine_scores(query, matrix)
    known_words = matrix.getnnz(axis=1)
    for row, i in enumerate(positions):
        if known_words[row] > 0:
            results[i] = rs._text_result(float(similarities[row]))
    return results


def calculate_project_text_similarity(freelancer, project, model=None):
    """TF-IDF cosine similarity between a freelancer profile and one project."""
    return batch_project_text_similarity(freelancer, [project], model)[0]


def calculate_category_score(freelancer, project):
    """
    Word overlap (Jaccard) between the two category texts, 0-1; None if either is blank.
    Both fields are FREE TEXT (e.g. "Web Development"), so exact equality would punish
    "Web Dev" vs "Web Development"; overlapping words earn partial credit instead.
    "Web Development" vs "Web Development" = 1.0, vs "Back-End Development" = 0.33.
    """
    mine = set(tokenize(clean_text(freelancer.get("category"))))
    theirs = set(tokenize(clean_text(project.get("category"))))
    if not mine or not theirs:
        return None
    return len(mine & theirs) / len(mine | theirs)


# ---------------------------------------------------------------------------
# Combined score
# ---------------------------------------------------------------------------
def calculate_project_match_score(freelancer, project, model=None, text_result=None):
    """
    Combine the five signals into one 0-1 score for a freelancer/project pair.
    `text_result` may be passed in (the ranking does this); otherwise it is computed.
    Returns a dict: overall (None if not eligible), eligible, exclusion_reason, skills, text,
    experience_score, budget_score, category_score, components_used, weights_used.
    """
    skills = calculate_project_skill_match(freelancer, project)
    text = text_result if text_result is not None else calculate_project_text_similarity(freelancer, project, model)
    scores = {
        "skills": skills["score"],
        "text": text["score"],
        "experience": rs.calculate_experience_score(project, freelancer),
        "budget": rs.calculate_budget_score(project, freelancer),
        "category": calculate_category_score(freelancer, project),
    }
    result = {
        "overall": None, "eligible": False, "exclusion_reason": None,
        "skills": skills, "text": text,
        "experience_score": scores["experience"], "budget_score": scores["budget"],
        "category_score": scores["category"],
        "components_used": [n for n in WEIGHTS if scores.get(n) is not None], "weights_used": {},
    }
    problem = rs.relevance_problem(skills, text)       # same two gates as Phase 9
    if problem:
        result["exclusion_reason"] = problem
        return result
    result["overall"], result["weights_used"] = rs.combine_scores(scores, WEIGHTS)
    result["eligible"] = True
    return result


# ---------------------------------------------------------------------------
# Explanation (second person, built only from facts present in the data)
# ---------------------------------------------------------------------------
def generate_project_recommendation_explanation(freelancer, project, match=None, model=None, noun="project"):
    """Short plain-English reason, addressed to the freelancer. Mentions only real data."""
    match = match or calculate_project_match_score(freelancer, project, model)
    parts = []

    skills = match["skills"]
    total = skills["required_total"]
    if total:
        matching, missing = skills["matching_skills"], skills["missing_skills"]
        where = "required skills" if skills["source"] == "required_skills" else f"skills mentioned in the {noun} description"
        if matching:
            sentence = f"You match {len(matching)} of {total} {where} ({', '.join(matching)})"
            sentence += (", mentioned in your profile text rather than listed as skills."
                         if skills.get("freelancer_skills_source") == "profile_text" else ".")
            if missing:
                sentence += f" Missing from your profile: {', '.join(missing)}."
            parts.append(sentence)
        elif skills["score"] is None:
            parts.append("Your profile does not list any skills.")
        else:
            parts.append(f"None of the {where} appear in your skill list.")

    similarity = match["text"]["similarity"]
    if similarity is not None and similarity >= rs.MIN_TEXT_SIM:
        strength = "closely" if similarity >= 0.30 else "somewhat"
        parts.append(f"Your profile text is {strength} similar to the {noun} description (similarity {similarity:.2f}).")

    if match["experience_score"] is not None:
        years = rs._positive_number(freelancer.get("experience_years"))
        level = str(project.get("experience_level")).upper()
        minimum = rs.EXPERIENCE_MIN_YEARS[level]
        asks = f"{level.lower()} level" + (f", about {rs._fmt_number(minimum)}+ years" if minimum else "")
        verb = "meets" if years >= minimum else "is below"
        parts.append(f"You have {rs._fmt_years(years)} of experience, which {verb} what the {noun} asks for ({asks}).")

    if match["budget_score"] is not None:
        rate = rs._positive_number(freelancer.get("hourly_rate"))
        budget = rs._positive_number(project.get("budget"))
        limit = f"{noun}'s hourly range (up to ${rs._fmt_number(budget)}/h)" if project.get("_range_top") \
            else f"{noun}'s hourly budget of ${rs._fmt_number(budget)}/h"
        if rate <= budget:
            parts.append(f"Your rate of ${rs._fmt_number(rate)}/h is within the {limit}.")
        else:
            over = round((rate / budget - 1) * 100)
            parts.append(f"Your rate of ${rs._fmt_number(rate)}/h is {over}% above the {limit}.")

    category_score = match["category_score"]
    if category_score is not None:
        mine, theirs = " ".join(str(freelancer.get("category")).split()), " ".join(str(project.get("category")).split())
        if category_score >= 0.999:
            parts.append(f"Same category as yours ({theirs}).")
        elif category_score > 0:
            parts.append(f"Related category ({theirs} vs your {mine}).")
        else:
            parts.append(f"Different category ({theirs} vs your {mine}).")

    return " ".join(parts) or "Matched on the information available in your profile."


# ---------------------------------------------------------------------------
# Ranking (pure: works on dicts, no database)
# ---------------------------------------------------------------------------
def is_open(project):
    """Only OPEN projects are recommended. (A missing status is treated as open.)"""
    status = project.get("status")
    return status is None or str(status).upper() == "OPEN"


def rank_projects(freelancer, projects, model=None):
    """
    Score and rank projects for ONE freelancer.

    Returns (ranked, excluded_counts): `ranked` = eligible recommendations, best first;
    `excluded_counts` = {"not_open": n, "not_relevant": n}. If the freelancer's own profile has
    nothing to match with, nothing is ranked. Only whitelisted public fields are copied.
    """
    excluded = {"not_open": 0, "not_relevant": 0}
    open_projects = []
    for project in projects:
        if is_open(project):
            open_projects.append(project)
        else:
            excluded["not_open"] += 1
    if not profile_is_ready(freelancer) or not open_projects:
        return [], excluded

    text_results = batch_project_text_similarity(freelancer, open_projects, model)
    ranked = []
    for project, text_result in zip(open_projects, text_results):
        match = calculate_project_match_score(freelancer, project, model, text_result=text_result)
        if not match["eligible"]:
            excluded["not_relevant"] += 1
            continue
        ranked.append({
            "project_id": str(project.get("_id")),
            "title": project.get("title"),
            "summary": summarize(project.get("description")),
            "required_skills": list(project.get("required_skills") or []),
            "budget": rs._positive_number(project.get("budget")),
            "budget_type": project.get("budget_type") or None,
            "experience_level": project.get("experience_level") or None,
            "category": project.get("category") or None,
            "location": project.get("location") or None,
            "deadline": project.get("deadline") or None,
            "created_at": project.get("created_at"),
            "match_score": round(match["overall"], 4),
            "match_percent": round(match["overall"] * 100),
            "matching_skills": match["skills"]["matching_skills"],
            "missing_skills": match["skills"]["missing_skills"],
            "skill_score": match["skills"]["score"],
            "skills_source": match["skills"]["freelancer_skills_source"],
            "required_source": match["skills"]["source"],
            "text_similarity": match["text"]["similarity"],
            "experience_score": match["experience_score"],
            "budget_score": match["budget_score"],
            "category_score": match["category_score"],
            "components_used": match["components_used"],
            "shared_terms": [],
            "explanation": generate_project_recommendation_explanation(freelancer, project, match),
        })

    ranked.sort(key=lambda r: (-r["match_score"], -len(r["matching_skills"]),
                               -(r["text_similarity"] or 0.0), (r["title"] or "").lower(), r["project_id"]))
    for position, item in enumerate(ranked, start=1):
        item["rank"] = position
    _attach_shared_terms(ranked, "project_id", freelancer, {str(p.get("_id")): p for p in open_projects}, model)
    return ranked, excluded


def _attach_shared_terms(ranked, id_key, freelancer, projects_by_id, model):
    """
    Phase 11: for the best-ranked results, list the words that make the freelancer's profile text and
    the project text similar (see ml.similarity.shared_terms). Fills item["shared_terms"]; empty when
    there is no model or no overlap. Only the top rs.SHARED_TERMS_LIMIT results are processed.
    """
    if model is None:
        return
    from ml.similarity import shared_terms
    profile = prepare_profile_text(freelancer)
    for item in ranked[:rs.SHARED_TERMS_LIMIT]:
        if item["text_similarity"]:
            item["shared_terms"] = shared_terms(model, profile, rs.project_text(projects_by_id[item[id_key]]),
                                                rs.SHARED_TERMS_K)


# ---------------------------------------------------------------------------
# Database layer - platform projects
# ---------------------------------------------------------------------------
def _to_object_id(value):
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value))
    except (InvalidId, TypeError):
        return None


def load_freelancer(db, user_id):
    """The freelancer's profile document (None if the id is invalid or no profile exists)."""
    oid = _to_object_id(user_id)
    if oid is None:
        return None
    return db.freelancers.find_one({"user_id": oid}, _FREELANCER_FIELDS)


def applied_project_ids(db, freelancer_oid):
    """
    Projects this freelancer has already applied to. The application workflow arrives in a
    later phase, so this is empty today; it reads the `applications` collection (schema:
    project_id, freelancer_id = the freelancer's user id) so the exclusion works as soon as
    applications exist.
    """
    return {doc["project_id"] for doc in db.applications.find({"freelancer_id": freelancer_oid}, {"project_id": 1})
            if doc.get("project_id") is not None}


def load_open_projects(db, exclude_ids=()):
    """OPEN projects, newest first, WITHOUT client information (client_id is not loaded)."""
    query = {"status": "OPEN"}
    if exclude_ids:
        query["_id"] = {"$nin": list(exclude_ids)}
    return list(db.projects.find(query, _PROJECT_FIELDS).sort("created_at", -1).limit(MAX_CANDIDATES))


def store_project_recommendations(db, freelancer_oid, ranked, model=None):
    """
    Save the top recommendations in `recommendations` with recommendation_type
    "freelancer_to_project". Upsert on (type, project, freelancer): regenerating UPDATES,
    never duplicates. Entries of THIS type and freelancer that are no longer recommended are
    removed; Phase 9's `client_to_freelancer` documents are never touched.
    Returns {"upserted": n, "modified": n, "removed": n}.
    """
    from pymongo import UpdateOne
    rs.ensure_recommendation_indexes(db)           # backfills Phase 9 docs + type-aware unique index
    now = datetime.now(timezone.utc)
    info = None
    if model is not None:
        info = {"tfidf_created_at": model.metadata.get("created_at"),
                "tfidf_documents": model.n_documents, "tfidf_features": model.n_features}

    top = ranked[:STORE_LIMIT]
    operations = []
    for item in top:
        operations.append(UpdateOne(
            {"recommendation_type": RECOMMENDATION_TYPE, "freelancer_id": freelancer_oid,
             "project_id": ObjectId(item["project_id"])},
            {"$set": {
                "match_score": item["match_score"], "matching_skills": item["matching_skills"],
                "missing_skills": item["missing_skills"], "skill_score": item["skill_score"],
                "experience_score": item["experience_score"], "budget_score": item["budget_score"],
                "category_score": item["category_score"], "text_similarity": item["text_similarity"],
                "explanation": item["explanation"], "components_used": item["components_used"],
                "weights": WEIGHTS, "algorithm_version": ALGORITHM_VERSION,
                "model_info": info, "generated_at": now,
            }, "$setOnInsert": {"created_at": now}},
            upsert=True))
    stats = {"upserted": 0, "modified": 0, "removed": 0}
    if operations:
        result = db.recommendations.bulk_write(operations, ordered=False)
        stats["upserted"], stats["modified"] = result.upserted_count, result.modified_count
    kept = [ObjectId(item["project_id"]) for item in top]
    stats["removed"] = db.recommendations.delete_many(
        {"recommendation_type": RECOMMENDATION_TYPE, "freelancer_id": freelancer_oid,
         "project_id": {"$nin": kept}}).deleted_count
    return stats


def _profile_summary(freelancer):
    """What the freelancer sees as 'based on your profile' (their own data only)."""
    return {
        "skills": list(freelancer.get("skills") or []),
        "experience_years": rs._positive_number(freelancer.get("experience_years")),
        "hourly_rate": rs._positive_number(freelancer.get("hourly_rate")),
        "category": freelancer.get("category") or None,
        "professional_title": freelancer.get("professional_title") or None,
    }


def build_project_recommendations(user_id, db=None, model=None, load_model=True, store=True):
    """
    Full pipeline for ONE freelancer (identified by their user id): load the profile, load
    open projects they have not applied to, score, rank, store. Returns a dict with the full
    ranked list and what the page needs. Saving is best-effort: if it fails the ranking is
    still returned. Does NO permission check - routes must pass the logged-in user's own id.
    """
    db = db if db is not None else rs.get_db()
    oid = _to_object_id(user_id)
    empty = {"recommendations": [], "total_candidates": 0, "total_eligible": 0,
             "excluded": {"not_open": 0, "not_relevant": 0}, "already_applied": 0,
             "profile_ready": False, "profile": None, "storage": None, "text_model_used": False,
             "warnings": [], "weights": dict(WEIGHTS), "algorithm_version": ALGORITHM_VERSION}
    freelancer = load_freelancer(db, oid) if oid is not None else None
    if freelancer is None:
        return empty

    warnings = []
    if model is None and load_model:
        model, warning = rs._get_text_model()
        if warning:
            warnings.append(warning)

    applied = applied_project_ids(db, oid)
    projects = load_open_projects(db, applied)
    ranked, excluded = rank_projects(freelancer, projects, model)

    storage = None
    if store and profile_is_ready(freelancer):
        try:
            storage = store_project_recommendations(db, oid, ranked, model)
        except Exception:
            logger.exception("Could not store project recommendations for freelancer %s", user_id)
            warnings.append("Recommendations could not be saved to the database this time.")

    return {**empty, "recommendations": ranked, "total_candidates": len(projects),
            "total_eligible": len(ranked), "excluded": excluded, "already_applied": len(applied),
            "profile_ready": profile_is_ready(freelancer), "profile": _profile_summary(freelancer),
            "storage": storage, "text_model_used": model is not None, "warnings": warnings}


def recommend_projects_for_freelancer(freelancer_id, top_n=10, db=None, model=None, load_model=True, store=True):
    """Top `top_n` projects for a freelancer's user id. Returns [] for an invalid id or no profile."""
    return build_project_recommendations(freelancer_id, db, model, load_model, store)["recommendations"][:top_n]


# ---------------------------------------------------------------------------
# Database layer - REAL Upwork jobs (read-only, computed on the fly)
# ---------------------------------------------------------------------------
def format_job_budget(job_type, low, high, budget):
    """Human label from the dataset's own numbers (USD). None when the posting gave none."""
    low, high, budget = rs._positive_number(low), rs._positive_number(high), rs._positive_number(budget)
    if job_type == "HOURLY":
        if low and high:
            return f"${rs._fmt_number(low)}–${rs._fmt_number(high)}/h"
        if high or low:
            return f"${rs._fmt_number(high or low)}/h"
        return None
    if job_type == "FIXED" and budget:          # never call an amount "fixed" when the type is unknown
        return f"${rs._fmt_number(budget)} fixed"
    return None


def job_as_project(api_job, processed):
    """
    Describe a real posting in the same shape as a project, so the SAME scoring code is used.
    required_skills = the skills the posting itself lists; experience level does not exist in
    the dataset (so that signal is unavailable); the hourly budget is the TOP of the posted range.
    """
    is_hourly = api_job.get("is_hourly")
    job_type = "HOURLY" if is_hourly is True else "FIXED" if is_hourly is False else None
    high = rs._positive_number(api_job.get("hourly_high")) or rs._positive_number(api_job.get("hourly_low"))
    return {
        "title": api_job.get("title"),
        "description": processed.get("cleaned_description") or "",
        "required_skills": list(processed.get("listed_skills") or []),
        "budget_type": job_type,
        "budget": high if job_type == "HOURLY" else rs._positive_number(api_job.get("budget")),
        "experience_level": None,
        "category": processed.get("category"),
        "_range_top": job_type == "HOURLY",
    }


def rank_jobs(freelancer, jobs, similarities, model=None):
    """
    Score REAL postings. `jobs` = list of {"api": <api_jobs doc>, "processed": <ml_processed_jobs doc>},
    `similarities` = {job_id: raw cosine from the Phase 8 model}. `model` (optional) is only used to list
    the words behind each text similarity (Phase 11). Returns the ranked list.
    """
    if not profile_is_ready(freelancer):
        return []
    ranked = []
    projects_by_id = {}
    for entry in jobs:
        api_job, processed = entry["api"], entry["processed"]
        job_id = str(api_job["_id"])
        project = job_as_project(api_job, processed)
        projects_by_id[job_id] = project
        match = calculate_project_match_score(freelancer, project, text_result=rs._text_result(similarities.get(job_id)))
        if not match["eligible"]:
            continue
        job_type = project["budget_type"]
        body = html.unescape(split_description(api_job.get("description"))[0])
        published = str(api_job.get("published_date") or "")[:10] or None
        ranked.append({
            "job_id": job_id,
            "title": api_job.get("title"),
            "summary": summarize(body),
            "country": api_job.get("location") or None,
            "job_type": job_type,
            "budget_label": format_job_budget(job_type, api_job.get("hourly_low"), api_job.get("hourly_high"), api_job.get("budget")),
            "published_date": published,
            "category": processed.get("category"),
            "required_skills": list(processed.get("listed_skills") or []),
            "match_score": round(match["overall"], 4),
            "match_percent": round(match["overall"] * 100),
            "matching_skills": match["skills"]["matching_skills"],
            "missing_skills": match["skills"]["missing_skills"],
            "skill_score": match["skills"]["score"],
            "skills_source": match["skills"]["freelancer_skills_source"],
            "required_source": match["skills"]["source"],
            "text_similarity": match["text"]["similarity"],
            "budget_score": match["budget_score"],
            "budget_value": project["budget"],            # the number the budget score used (top of an hourly range)
            "category_score": match["category_score"],
            "components_used": match["components_used"],
            "shared_terms": [],
            "explanation": generate_project_recommendation_explanation(freelancer, project, match, noun="job posting"),
        })
    ranked.sort(key=lambda r: (-r["match_score"], -len(r["matching_skills"]),
                               -(r["text_similarity"] or 0.0), (r["title"] or "").lower(), r["job_id"]))
    for position, item in enumerate(ranked, start=1):
        item["rank"] = position
    _attach_shared_terms(ranked, "job_id", freelancer, projects_by_id, model)
    return ranked


def build_job_recommendations(user_id, db=None, model=None, load_model=True):
    """
    Recommend REAL Upwork postings. Retrieve-then-rerank:
      1. the Phase 8 model finds the JOB_CANDIDATE_POOL postings whose TEXT is closest to the profile
         (one fast sparse product over all ~50k jobs - no full similarity matrix),
      2. those are re-scored with the same five-signal formula and the best are returned.
    Read-only: nothing is written anywhere. Needs the trained Phase 8 model and Phase 7 output.
    """
    db = db if db is not None else rs.get_db()
    result = {"recommendations": [], "pool_size": 0, "profile_ready": False, "profile": None,
              "text_model_used": False, "warnings": [], "weights": dict(WEIGHTS),
              "algorithm_version": ALGORITHM_VERSION}
    freelancer = load_freelancer(db, user_id)
    if freelancer is None:
        return result
    result["profile_ready"] = profile_is_ready(freelancer)
    result["profile"] = _profile_summary(freelancer)

    if model is None and load_model:
        model, warning = rs._get_text_model()
        if warning:
            result["warnings"].append(warning)
    if model is None:
        result["warnings"].append("Real Upwork job recommendations need the trained TF-IDF model "
                                  "(run: python ml/train_model.py).")
        return result
    result["text_model_used"] = True
    if not result["profile_ready"]:
        return result

    from ml.similarity import similar_to_text
    neighbours = similar_to_text(model, prepare_profile_text(freelancer), k=JOB_CANDIDATE_POOL)
    result["pool_size"] = len(neighbours)
    if not neighbours:
        return result

    similarities = {n.job_id: n.score for n in neighbours}
    ids = [oid for oid in (_to_object_id(n.job_id) for n in neighbours) if oid is not None]
    processed = {str(d["source_id"]): d for d in db.ml_processed_jobs.find(
        {"source_id": {"$in": ids}}, {"source_id": 1, "listed_skills": 1, "category": 1, "cleaned_description": 1})}
    api_jobs = {str(d["_id"]): d for d in db.api_jobs.find(            # read-only
        {"_id": {"$in": ids}}, {"title": 1, "description": 1, "location": 1, "is_hourly": 1, "hourly_low": 1,
                                "hourly_high": 1, "budget": 1, "published_date": 1})}
    entries = [{"api": api_jobs[jid], "processed": processed[jid]} for jid in similarities
               if jid in api_jobs and jid in processed]
    result["recommendations"] = rank_jobs(freelancer, entries, similarities, model)[:JOB_RESULT_LIMIT]
    return result
