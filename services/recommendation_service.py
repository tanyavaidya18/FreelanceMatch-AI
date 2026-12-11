"""
Client -> Freelancer recommendation service (Phase 9).

Given a project posted by a client, rank the freelancers on the platform by how
well their profile fits. The score is a transparent WEIGHTED COMBINATION of four
signals (a "hybrid" approach):

  1. skills      How many of the project's required skills the freelancer lists
                 (if they list none, skills mentioned in their own title/bio are used).
  2. text        TF-IDF cosine similarity between the project text and the
                 freelancer's profile text (re-uses the Phase 8 saved model).
  3. experience  Freelancer's years of experience vs. the project's level.
  4. budget      Freelancer's hourly rate vs. the project's hourly budget.

HOW THE FINAL SCORE IS BUILT
----------------------------
    overall = sum(weight_i * score_i) / sum(weight_i)      (over AVAILABLE signals)

Every score_i is between 0 and 1, so `overall` is too (shown as a percentage).
If a signal cannot be computed (the freelancer left a field empty, or the units
are not comparable) it is LEFT OUT and the remaining weights are re-scaled -
a missing field is never counted as a zero.

WHY THESE WEIGHTS?  (skills 45 %, text 30 %, experience 15 %, budget 10 %)
-------------------------------------------------------------------------
* skills 45 %  - the client explicitly lists the skills they need, so this is the
                 most direct and reliable signal.
* text 30 %    - TF-IDF only matches shared WORDS (no understanding of meaning),
                 and Phase 8 measured that typical similarities are low (median
                 best-match 0.28 between two real jobs). Useful, but noisier.
* experience 15 % - relevant, but coarse: it is one number and defaults to 0.
* budget 10 %  - only comparable for hourly projects, and a rate mismatch is
                 negotiable. It should nudge the order, not decide it.
These weights are DESIGN CHOICES, not values learned from data: there is no
ground truth yet (no hiring outcomes). Changing them needs only the WEIGHTS dict.

WHAT THIS MODULE DOES NOT DO
----------------------------
No fake data is created. It only reads `freelancers`, `users` (name only) and
`projects`, and writes to the `recommendations` collection. `api_jobs` is
never touched. The scores have NOT been evaluated against real hiring decisions.
"""

import logging
import math
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId

from ml.preprocessing import clean_text, tokenize
from ml.profile_text import prepare_profile_text
from ml.skill_extractor import extract_skills
from utils.db import get_db

logger = logging.getLogger(__name__)

ALGORITHM_VERSION = "1.0"

# Value of the `recommendation_type` field on every document this service stores in the
# `recommendations` collection. (Phase 10 stores "freelancer_to_project" documents in the
# same collection, so each direction must only ever touch its own type.)
RECOMMENDATION_TYPE = "client_to_freelancer"

# ---------------------------------------------------------------------------
# Tunable settings (all in one place)
# ---------------------------------------------------------------------------
WEIGHTS = {"skills": 0.45, "text": 0.30, "experience": 0.15, "budget": 0.10}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "WEIGHTS must add up to 1"

# A raw cosine similarity of 0.5 or more counts as a FULL text match (score 1.0).
# Chosen from Phase 8's measurement on real jobs: only ~15 % of jobs have a best
# match >= 0.5, so 0.5 already means "strongly similar". Lower values scale down
# linearly. This is an assumption - it has not been tuned on hiring outcomes.
TEXT_SIM_FULL = 0.5

# Minimum raw text similarity for a freelancer with NO matching skill to still
# be recommended (the weakest top-1 match in Phase 8's sample was 0.14).
MIN_TEXT_SIM = 0.10

# Minimum years of experience each project level asks for (assumption, adjustable).
EXPERIENCE_MIN_YEARS = {"ENTRY": 0.0, "INTERMEDIATE": 2.0, "EXPERT": 5.0}

MAX_CANDIDATES = 5000     # safety cap on freelancer profiles scored per request
SHARED_TERMS_LIMIT = 50   # Phase 11: results that get a word-level text explanation
SHARED_TERMS_K = 5        # ...and how many words are listed for each
STORE_LIMIT = 100         # how many top recommendations are saved per project

_FREELANCER_FIELDS = {
    "user_id": 1, "professional_title": 1, "bio": 1, "skills": 1,
    "experience_years": 1, "hourly_rate": 1, "location": 1,
    "availability": 1, "category": 1, "portfolio": 1,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _positive_number(value):
    """A real number > 0, otherwise None. (0 is the registration default, so it means 'not provided'.)"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or number <= 0:
        return None
    return number


def _fmt_number(value):
    """3.0 -> '3', 3.5 -> '3.5'"""
    return f"{value:g}"


def _fmt_years(years):
    return f"{_fmt_number(years)} year" + ("" if years == 1 else "s")


# ---------------------------------------------------------------------------
# 1. Skills
# ---------------------------------------------------------------------------
def canonical_skill_map(skills):
    """
    Turn a skills list (or comma string) into {matching_key: display_name}.

    Skills are normalised with the Phase 7 skill dictionary so different
    spellings match: "ReactJS" / "react.js" -> React, "postgres" -> PostgreSQL.
    A skill the dictionary does not know is kept as the user wrote it
    (compared case-insensitively), so uncommon skills still match each other.
    """
    if skills is None:
        return {}
    if isinstance(skills, str):
        skills = skills.split(",")
    result = {}
    for raw in skills:
        if not isinstance(raw, str):
            continue
        text = clean_text(raw)
        if not text:
            continue
        known = extract_skills(text)
        if known:
            for name in known:
                result.setdefault(name.lower(), name)
        else:
            result.setdefault(text, " ".join(raw.split()))
    return result


def calculate_skill_match(project, freelancer):
    """
    Compare the project's required skills with the freelancer's listed skills.

    Returns a dict:
        score            matched / required (0-1), or None if it cannot be computed
        freelancer_skills_source  "listed" (the skills field), "profile_text" (skills the
                         freelancer mentions in their title/bio because they listed none), or None
        matching_skills  required skills the freelancer lists
        missing_skills   required skills the freelancer does not list
        required_total   number of required skills
        source           "required_skills" (typed by the client), "description"
                         (skills the Phase 7 dictionary found in the project text),
                         or None
    The score is None (left out of the total, NOT zero) when the project has no
    skills to compare, or when the freelancer neither lists nor mentions any skill.
    """
    required = canonical_skill_map(project.get("required_skills"))
    source = "required_skills" if required else None
    if not required:
        text = f"{clean_text(project.get('title'))} . {clean_text(project.get('description'))}"
        required = {name.lower(): name for name in extract_skills(text)}
        source = "description" if required else None

    result = {"score": None, "matching_skills": [], "missing_skills": [],
              "required_total": len(required), "source": source, "freelancer_skills_source": None}
    if not required:
        return result

    owned = canonical_skill_map(freelancer.get("skills"))
    owned_source = "listed" if owned else None
    if not owned:
        # No skills listed: use skills the freelancer MENTIONS in their own title/bio (found with the
        # Phase 7 dictionary - present in their text, never invented). Without this, a profile with
        # blank skills would be judged on the other signals alone and could look like a perfect match.
        profile_text = f"{clean_text(freelancer.get('professional_title'))} . {clean_text(freelancer.get('bio'))}"
        owned = {name.lower(): name for name in extract_skills(profile_text)}
        owned_source = "profile_text" if owned else None
    result["freelancer_skills_source"] = owned_source

    matching = [name for key, name in required.items() if key in owned]
    result["matching_skills"] = matching
    result["missing_skills"] = [name for key, name in required.items() if key not in owned]
    if owned:                                   # nothing listed AND nothing mentioned -> left out, not scored 0
        result["score"] = len(matching) / len(required)
    return result


# ---------------------------------------------------------------------------
# 2. Text similarity (re-uses the Phase 8 TF-IDF model)
# ---------------------------------------------------------------------------
def project_text(project):
    """Project title + description + required skills, in Phase 7 'processed text' format."""
    skills = project.get("required_skills") or []
    skills = skills.split(",") if isinstance(skills, str) else skills
    pieces = [project.get("title"), project.get("description")] + [s for s in skills if isinstance(s, str)]
    return " ".join(tokenize(clean_text(" . ".join(p for p in pieces if isinstance(p, str)))))


def _text_result(similarity):
    if similarity is None:
        return {"similarity": None, "score": None}
    return {"similarity": similarity, "score": min(1.0, similarity / TEXT_SIM_FULL)}


def batch_text_similarity(project, freelancers, model):
    """
    Cosine similarity between the project and MANY freelancer profiles at once.
    Returns a list aligned with `freelancers` of {"similarity", "score"} dicts.
    Both values are None (signal unavailable, not zero) when there is no model,
    the project text is empty, none of its words are in the model's vocabulary,
    or the freelancer's profile text is empty / has no known words.
    """
    results = [_text_result(None) for _ in freelancers]
    if model is None or not freelancers:
        return results
    query_text = project_text(project)
    if not query_text:
        return results
    query = model.transform(query_text)
    if query.nnz == 0:
        return results

    from ml.similarity import cosine_scores        # imported here to keep app start-up light
    texts = [prepare_profile_text(f) for f in freelancers]
    positions = [i for i, t in enumerate(texts) if t]
    if not positions:
        return results
    matrix = model.transform([texts[i] for i in positions])
    similarities = cosine_scores(query, matrix)
    known_words = matrix.getnnz(axis=1)
    for row, i in enumerate(positions):
        if known_words[row] > 0:
            results[i] = _text_result(float(similarities[row]))
    return results


def calculate_text_similarity(project, freelancer, model=None):
    """TF-IDF cosine similarity between one project and one freelancer profile."""
    return batch_text_similarity(project, [freelancer], model)[0]


# ---------------------------------------------------------------------------
# 3. Experience and 4. Budget
# ---------------------------------------------------------------------------
def calculate_experience_score(project, freelancer):
    """
    1.0 if the freelancer has at least the years the project's level asks for,
    otherwise years / required_years. None if the project has no level or the
    freelancer has not entered experience (0 is the registration default, so it
    counts as 'not provided'). More experience than required is not penalised.
    """
    minimum = EXPERIENCE_MIN_YEARS.get(str(project.get("experience_level") or "").upper())
    years = _positive_number(freelancer.get("experience_years"))
    if minimum is None or years is None:
        return None
    if minimum == 0:
        return 1.0
    return min(1.0, years / minimum)


def calculate_budget_score(project, freelancer):
    """
    1.0 if the freelancer's hourly rate is within the project's hourly budget;
    falling linearly to 0 at twice the budget. Both amounts are in USD per hour.
    Only HOURLY projects are compared: a FIXED budget is a total price and cannot
    be compared with an hourly rate without guessing the hours, so it returns None.
    """
    if str(project.get("budget_type") or "").upper() != "HOURLY":
        return None
    budget = _positive_number(project.get("budget"))
    rate = _positive_number(freelancer.get("hourly_rate"))
    if budget is None or rate is None:
        return None
    ratio = rate / budget
    return 1.0 if ratio <= 1.0 else max(0.0, 1.0 - (ratio - 1.0))


# ---------------------------------------------------------------------------
# Shared by Phase 9 and Phase 10 (so the combining rules exist in ONE place)
# ---------------------------------------------------------------------------
def relevance_problem(skills, text):
    """
    The two eligibility gates. Returns None if the candidate may be recommended,
    otherwise a short reason. `skills` / `text` are the dicts produced by
    calculate_skill_match / calculate_text_similarity.
    """
    # Gate 1: we need at least one CONTENT signal (skills or text) to say anything.
    if skills["score"] is None and text["score"] is None:
        return "nothing to compare (no usable skills or profile text)"
    # Gate 2: experience/budget/category alone must never make an unrelated candidate look good.
    similarity = text["similarity"]
    if not skills["matching_skills"] and (similarity is None or similarity < MIN_TEXT_SIM):
        return "no matching skills and low text similarity"
    return None


def combine_scores(scores, weights):
    """
    Weighted average over the AVAILABLE signals only.
    `scores` maps signal name -> 0-1 score or None (unavailable). Returns
    (overall 0-1 or None, weights_used) where weights_used are the re-scaled weights
    (they add up to 1). A missing signal is left out - it is never counted as zero.
    """
    available = {name: score for name, score in scores.items() if score is not None}
    if not available:
        return None, {}
    total_weight = sum(weights[name] for name in available)
    overall = sum(weights[name] * score for name, score in available.items()) / total_weight
    return min(1.0, max(0.0, overall)), {name: weights[name] / total_weight for name in available}


# ---------------------------------------------------------------------------
# Combined score
# ---------------------------------------------------------------------------
def calculate_match_score(project, freelancer, model=None, text_result=None):
    """
    Combine the four signals into one 0-1 score for a project/freelancer pair.

    `text_result` may be passed in (the batch ranking does this); otherwise it is
    computed from `model`. Returns a dict:
        overall           0-1 (None if the freelancer is not eligible)
        eligible          False if there is nothing to compare or no relevance
        exclusion_reason  why not (None if eligible)
        skills / text     detail dicts;  experience_score, budget_score
        components_used   which signals were available
        weights_used      the re-scaled weights that were applied (sum to 1)
    """
    skills = calculate_skill_match(project, freelancer)
    text = text_result if text_result is not None else calculate_text_similarity(project, freelancer, model)
    scores = {
        "skills": skills["score"],
        "text": text["score"],
        "experience": calculate_experience_score(project, freelancer),
        "budget": calculate_budget_score(project, freelancer),
    }
    available = {name: score for name, score in scores.items() if score is not None}

    result = {
        "overall": None, "eligible": False, "exclusion_reason": None,
        "skills": skills, "text": text,
        "experience_score": scores["experience"], "budget_score": scores["budget"],
        "components_used": [n for n in WEIGHTS if n in available], "weights_used": {},
    }

    problem = relevance_problem(skills, text)
    if problem:
        result["exclusion_reason"] = problem
        return result

    result["overall"], result["weights_used"] = combine_scores(scores, WEIGHTS)
    result["eligible"] = True
    return result


# ---------------------------------------------------------------------------
# Explanation (built only from facts present in the data)
# ---------------------------------------------------------------------------
def generate_recommendation_explanation(project, freelancer, match=None, model=None):
    """Short plain-English reason for a recommendation. Mentions only real, available data."""
    match = match or calculate_match_score(project, freelancer, model)
    parts = []

    skills = match["skills"]
    total = skills["required_total"]
    if total:
        matching, missing = skills["matching_skills"], skills["missing_skills"]
        where = "required skills" if skills["source"] == "required_skills" else "skills mentioned in the project description"
        if matching:
            sentence = f"Matches {len(matching)} of {total} {where} ({', '.join(matching)})"
            sentence += (", mentioned in the profile text rather than listed as skills."
                         if skills.get("freelancer_skills_source") == "profile_text" else ".")
            if missing:
                sentence += f" Not listed: {', '.join(missing)}."
            parts.append(sentence)
        elif skills["score"] is None:
            parts.append("This profile does not list any skills.")
        else:
            parts.append(f"None of the {where} appear in this profile's skill list.")

    similarity = match["text"]["similarity"]
    if similarity is not None and similarity >= MIN_TEXT_SIM:
        strength = "closely" if similarity >= 0.30 else "somewhat"
        parts.append(f"Profile text is {strength} similar to the project description (similarity {similarity:.2f}).")

    if match["experience_score"] is not None:
        years = _positive_number(freelancer.get("experience_years"))
        level = str(project.get("experience_level")).upper()
        minimum = EXPERIENCE_MIN_YEARS[level]
        asks = f"{level.lower()} level" + (f", about {_fmt_number(minimum)}+ years" if minimum else "")
        verb = "meets" if years >= minimum else "is below"
        parts.append(f"Has {_fmt_years(years)} of experience, which {verb} what the project asks for ({asks}).")

    if match["budget_score"] is not None:
        rate = _positive_number(freelancer.get("hourly_rate"))
        budget = _positive_number(project.get("budget"))
        if rate <= budget:
            parts.append(f"Hourly rate ${_fmt_number(rate)}/h is within the project's hourly budget of ${_fmt_number(budget)}/h.")
        else:
            over = round((rate / budget - 1) * 100)
            parts.append(f"Hourly rate ${_fmt_number(rate)}/h is {over}% above the project's hourly budget of ${_fmt_number(budget)}/h.")

    return " ".join(parts) or "Matched on the information available in this profile."


# ---------------------------------------------------------------------------
# Ranking (pure: works on dicts, no database)
# ---------------------------------------------------------------------------
def rank_freelancers(project, freelancers, model=None):
    """
    Score and rank freelancer profiles for a project.

    `freelancers` is a list of dicts: the freelancer's profile fields plus
    "user_id" and "name". Returns (ranked, excluded_counts) where `ranked` is the
    list of eligible recommendations, best first, and excluded_counts says how
    many profiles were left out and why.

    Only whitelisted, public-safe fields are copied into each recommendation, so
    nothing private (e-mail, password hash, ...) can leak into the output.
    """
    text_results = batch_text_similarity(project, freelancers, model)
    ranked, excluded = [], {"incomplete_profile": 0, "not_relevant": 0}

    for freelancer, text_result in zip(freelancers, text_results):
        if not prepare_profile_text(freelancer) and not canonical_skill_map(freelancer.get("skills")):
            excluded["incomplete_profile"] += 1          # nothing on the profile to match against
            continue
        match = calculate_match_score(project, freelancer, model, text_result=text_result)
        if not match["eligible"]:
            excluded["not_relevant"] += 1
            continue
        ranked.append({
            "freelancer_id": str(freelancer.get("user_id")),
            "name": freelancer.get("name"),
            "professional_title": freelancer.get("professional_title") or None,
            "skills": list(freelancer.get("skills") or []),
            "experience_years": _positive_number(freelancer.get("experience_years")),
            "hourly_rate": _positive_number(freelancer.get("hourly_rate")),
            "location": freelancer.get("location") or None,
            "availability": freelancer.get("availability") or None,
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
            "components_used": match["components_used"],
            "shared_terms": [],
            "explanation": generate_recommendation_explanation(project, freelancer, match),
        })

    ranked.sort(key=lambda r: (-r["match_score"], -len(r["matching_skills"]),
                               -(r["text_similarity"] or 0.0), (r["name"] or "").lower(), r["freelancer_id"]))
    for position, item in enumerate(ranked, start=1):
        item["rank"] = position
    _attach_shared_terms(ranked, project, freelancers, model)
    return ranked, excluded


def _attach_shared_terms(ranked, project, freelancers, model):
    """
    Phase 11: for the best-ranked results, list the words that make the profile and the project
    texts similar (see ml.similarity.shared_terms). Fills item["shared_terms"]; empty when there is
    no model or no overlap. Only the top SHARED_TERMS_LIMIT results are processed (keeps it fast).
    """
    if model is None:
        return
    from ml.similarity import shared_terms
    query = project_text(project)
    profiles = {str(f.get("user_id")): f for f in freelancers}
    for item in ranked[:SHARED_TERMS_LIMIT]:
        if item["text_similarity"]:
            item["shared_terms"] = shared_terms(model, query, prepare_profile_text(profiles[item["freelancer_id"]]),
                                                SHARED_TERMS_K)


# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------
def _get_text_model():
    """
    Load the saved Phase 8 TF-IDF model (from disk once, then memory - never trains).
    Returns (model, warning). If it has not been trained yet, recommendations still
    work using the other signals and a warning is shown to the user.
    """
    try:
        from ml.model_utils import ModelNotTrainedError, get_model
        return get_model(), None
    except ModelNotTrainedError:
        logger.warning("TF-IDF model not trained; text similarity unavailable.")
        return None, ("Text similarity is switched off because the TF-IDF model has not been "
                      "trained yet (run: python ml/train_model.py). Scores use the other signals only.")
    except Exception:                                   # e.g. scikit-learn missing / unreadable file
        logger.exception("Could not load the TF-IDF model.")
        return None, "Text similarity is unavailable right now. Scores use the other signals only."


def load_candidates(db):
    """
    All freelancer profiles joined with the user's DISPLAY NAME only (never email or
    password). Profiles whose user account no longer exists are skipped.
    """
    profiles = list(db.freelancers.find({}, _FREELANCER_FIELDS).limit(MAX_CANDIDATES))
    names = {u["_id"]: u.get("name") for u in db.users.find(
        {"_id": {"$in": [p["user_id"] for p in profiles if p.get("user_id")]}, "role": "FREELANCER"},
        {"name": 1})}
    candidates = []
    for profile in profiles:
        uid = profile.get("user_id")
        if uid in names:
            candidates.append({**profile, "name": names[uid]})
    return candidates


_LEGACY_INDEX = "project_id_1_freelancer_id_1"      # Phase 9's original unique index (no type)
_TYPED_INDEX = "recommendation_type_1_project_id_1_freelancer_id_1"


def ensure_recommendation_indexes(db):
    """
    Make the `recommendations` collection safe for BOTH directions (Phase 9 and Phase 10).
    Idempotent; only the `recommendations` collection is touched:
      1. Documents stored before Phase 10 have no `recommendation_type`. Before Phase 10 only
         this service wrote to the collection, so they are all client_to_freelancer - backfill it.
      2. Drop Phase 9's unique index on (project_id, freelancer_id): it would make a
         freelancer_to_project record collide with a client_to_freelancer one for the same pair.
      3. One recommendation per (type, project, freelancer).
    """
    collection = db.recommendations
    collection.update_many({"recommendation_type": {"$exists": False}},
                           {"$set": {"recommendation_type": RECOMMENDATION_TYPE}})
    if _LEGACY_INDEX in collection.index_information():
        collection.drop_index(_LEGACY_INDEX)
    collection.create_index([("recommendation_type", 1), ("project_id", 1), ("freelancer_id", 1)],
                            unique=True, name=_TYPED_INDEX)


def store_recommendations(db, project_id, ranked, model=None):
    """
    Save the top recommendations in the `recommendations` collection.
    * Upsert on (project_id, freelancer_id): regenerating UPDATES, never duplicates.
    * Entries for this project that are no longer recommended are removed, so the
      collection always matches the latest ranking. Only `client_to_freelancer` documents
      are ever replaced or removed here - Phase 10's `freelancer_to_project` documents for the
      same project are never touched. Only the `recommendations` collection is touched.
    Returns {"upserted": n, "modified": n, "removed": n}.
    """
    from pymongo import UpdateOne
    ensure_recommendation_indexes(db)
    now = datetime.now(timezone.utc)
    info = None
    if model is not None:
        info = {"tfidf_created_at": model.metadata.get("created_at"),
                "tfidf_documents": model.n_documents, "tfidf_features": model.n_features}

    top = ranked[:STORE_LIMIT]
    operations = []
    for item in top:
        operations.append(UpdateOne(
            {"recommendation_type": RECOMMENDATION_TYPE, "project_id": project_id,
             "freelancer_id": ObjectId(item["freelancer_id"])},
            {"$set": {
                "match_score": item["match_score"], "matching_skills": item["matching_skills"],
                "missing_skills": item["missing_skills"], "skill_score": item["skill_score"],
                "experience_score": item["experience_score"], "budget_score": item["budget_score"],
                "text_similarity": item["text_similarity"], "explanation": item["explanation"],
                "components_used": item["components_used"], "weights": WEIGHTS,
                "algorithm_version": ALGORITHM_VERSION, "model_info": info, "generated_at": now,
            }, "$setOnInsert": {"created_at": now}},
            upsert=True))
    stats = {"upserted": 0, "modified": 0, "removed": 0}
    if operations:
        result = db.recommendations.bulk_write(operations, ordered=False)
        stats["upserted"], stats["modified"] = result.upserted_count, result.modified_count
    kept = [ObjectId(item["freelancer_id"]) for item in top]
    stats["removed"] = db.recommendations.delete_many(
        {"recommendation_type": RECOMMENDATION_TYPE, "project_id": project_id,
         "freelancer_id": {"$nin": kept}}).deleted_count
    return stats


def build_recommendations(project, db=None, model=None, load_model=True, store=True):
    """
    Full pipeline for one project document: load candidates, score, rank, store.
    Returns a dict with the full ranked list and information the page needs
    (warnings, how many profiles were excluded and why, model details).
    Saving to MongoDB is best-effort: if it fails the ranking is still returned.
    """
    db = db if db is not None else get_db()
    warnings = []
    if model is None and load_model:
        model, warning = _get_text_model()
        if warning:
            warnings.append(warning)

    candidates = load_candidates(db)
    ranked, excluded = rank_freelancers(project, candidates, model)

    storage = None
    if store:
        try:
            storage = store_recommendations(db, project["_id"], ranked, model)
        except Exception:
            logger.exception("Could not store recommendations for project %s", project.get("_id"))
            warnings.append("Recommendations could not be saved to the database this time.")

    return {
        "recommendations": ranked, "total_candidates": len(candidates),
        "total_eligible": len(ranked), "excluded": excluded, "storage": storage,
        "text_model_used": model is not None, "warnings": warnings,
        "weights": dict(WEIGHTS), "algorithm_version": ALGORITHM_VERSION,
    }


def recommend_freelancers_for_project(project_id, top_n=10, db=None, model=None, load_model=True, store=True):
    """
    Top `top_n` freelancers for a project id (string or ObjectId).
    Returns [] if the id is invalid or the project does not exist.
    NOTE: this does no permission check - routes must verify ownership first.
    """
    db = db if db is not None else get_db()
    try:
        pid = project_id if isinstance(project_id, ObjectId) else ObjectId(str(project_id))
    except (InvalidId, TypeError):
        return []
    project = db.projects.find_one({"_id": pid})
    if project is None:
        return []
    return build_recommendations(project, db, model, load_model, store)["recommendations"][:top_n]
