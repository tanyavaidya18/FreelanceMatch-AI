"""
Semantic + hybrid recommendations (Phase 16).

Three modes, one result format:

  tfidf     the shipped Phase 8 TF-IDF cosine only (baseline; the TF-IDF engine itself is untouched)
  semantic  cosine between embeddings (sentence-transformers, or the offline LSA fallback)
  hybrid    weighted combination of five signals (below) plus a small personalisation boost

HYBRID SCORE
------------
    components (each 0-1 or None = unavailable):
      tfidf       min(1, tfidf_cosine / TEXT_SIM_FULL)           TEXT_SIM_FULL = 0.5   (as Phase 9/10)
      semantic    min(1, embedding_cosine / SEMANTIC_FULL[backend])
      skills      matched required skills / required skills      (Phase 9 code, spelling-normalised)
      experience  years vs. the project's level                  (Phase 9 code)
      budget      freelancer hourly rate vs. hourly budget, CURRENCY-AWARE: dataset jobs (api_jobs) are USD,
                  platform projects and freelancer rates are DEFAULT_CURRENCY (INR); USD is converted at the
                  configured, approximate USD_TO_INR rate. Only hourly budgets are compared (fixed prices are not).
    base   = sum(w_i * s_i) / sum(w_i)  over the AVAILABLE components (a missing signal is left out, never 0)
    weights: HYBRID_WEIGHTS (design choices, not learned): tfidf .20, semantic .30, skills .30, experience .10, budget .10

PERSONALISATION (hybrid mode, freelancers only)
-----------------------------------------------
    affinity = min(1, cos(candidate, interest) / SEMANTIC_FULL)       interest = weighted mean embedding of the
               projects the freelancer APPLIED to (weight 1.0) and SAVED (weight 0.5; collection saved_projects with
               user_id/freelancer_id and project_id or job_id). Without embeddings: Jaccard overlap of the skills.
    final  = min(1, base + PERSONAL_BOOST_MAX * affinity)             PERSONAL_BOOST_MAX = 0.10 (at most 10 points)
Applied projects are hidden from the list; saved ones are boosted. No history -> no boost (and it is stated).

COLD START
----------
A freelancer with an empty profile has nothing to match: recommend_for_cold_start() returns the most-applied-to and
newest OPEN projects, labelled cold_start=True ("popular / recent", not "matched to you").

GRACEFUL DEGRADATION
--------------------
Every result carries mode_requested, mode_used, backend and warnings. Missing embeddings/model -> the next best mode
(hybrid -> hybrid without semantic -> basic skills/experience/budget); never an exception.

CACHING
-------
Dataset embeddings: memory-mapped (ml/embeddings.get_store). Freelancer/project vectors: MongoDB `embedding_cache`
keyed by (entity_type, entity_id, backend) with a text hash. Result lists: in-memory TTLCache (RECOMMENDATION_CACHE_TTL).
The 53,058 x 53,058 similarity matrix is never built; dataset retrieval is a chunked top-k.

Read-only except `embedding_cache`, `notifications` and `evaluation_reports`. api_jobs is only read.
"""

import copy
import html
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import numpy as np
from bson import ObjectId

import services.freelancer_recommendation_service as frs
import services.recommendation_service as rs
from config import Config
from ml import embeddings as emb
from ml.preprocessing import clean_text, split_description, tokenize
from ml.profile_text import prepare_profile_text
from utils.common import to_oid, utcnow
from utils.currency import to_default_currency
from utils.db import get_db

logger = logging.getLogger(__name__)

MODES = ("tfidf", "semantic", "hybrid")
HYBRID_WEIGHTS = {"tfidf": 0.20, "semantic": 0.30, "skills": 0.30, "experience": 0.10, "budget": 0.10}
assert abs(sum(HYBRID_WEIGHTS.values()) - 1.0) < 1e-9
COMPONENTS = ("tfidf", "semantic", "skills", "experience", "budget")
LABELS = {"tfidf": "TF-IDF text similarity", "semantic": "Semantic similarity", "skills": "Skill overlap",
          "experience": "Experience fit", "budget": "Budget compatibility"}
TEXT_SIM_FULL = rs.TEXT_SIM_FULL
# Embedding cosine that counts as a FULL match per backend (assumptions; not tuned on hiring outcomes).
SEMANTIC_FULL = {emb.BACKEND_LSA: 0.80, emb.BACKEND_ST: 0.60}
MIN_SEMANTIC = {emb.BACKEND_LSA: 0.30, emb.BACKEND_ST: 0.25}     # below this a text-only match is not recommended
PERSONAL_BOOST_MAX = 0.10
SAVED_WEIGHT, APPLIED_WEIGHT = 0.5, 1.0
JOB_POOL = 300                  # dataset postings retrieved per signal before re-ranking
MAX_K = 100
NOTIFY_INTERVAL = timedelta(hours=24)
REPORT_KIND = "semantic"
REPORT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "semantic_evaluation.json")

_cache = emb.TTLCache(max_items=300)


def clear_cache():
    _cache.clear()


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def _tfidf_model():
    """The shared Phase 8 model, or None (warning text is not needed here; availability is reported)."""
    try:
        from ml.model_utils import get_model
        return get_model()
    except Exception:
        return None


def _backend_candidates():
    pref = (Config.EMBEDDING_BACKEND or "auto").lower()
    return [emb.BACKEND_ST, emb.BACKEND_LSA] if pref == "auto" else [pref]


def _embedder():
    """Usable embedder for platform entities (profiles/projects) or None."""
    try:
        return emb.get_embedder()
    except Exception:
        logger.exception("Embedder lookup failed")
        return None


def _dataset_semantic():
    """(embedder, store) of the same backend for dataset retrieval, or (None, None)."""
    if not Config.SEMANTIC_ENABLED:
        return None, None
    for name in _backend_candidates():
        store = emb.get_store(name)
        if store is None:
            continue
        embedder = emb.get_embedder(name)
        if embedder is not None:
            return embedder, store
    return None, None


def status():
    """What is available right now (for the UI and docs)."""
    embedder, store = _dataset_semantic()
    return {"semantic_enabled": bool(Config.SEMANTIC_ENABLED), "tfidf_available": _tfidf_model() is not None,
            "platform_backend": getattr(_embedder(), "backend", None),
            "dataset_backend": getattr(embedder, "backend", None),
            "dataset_rows": None if store is None else int(store.matrix.shape[0]),
            "weights": dict(HYBRID_WEIGHTS)}


def _resolve_mode(mode, semantic_ok, tfidf_ok, warnings):
    mode = mode if mode in MODES else "hybrid"
    used = mode
    if mode == "semantic" and not semantic_ok:
        used = "tfidf" if tfidf_ok else "basic"
        warnings.append("Semantic embeddings are not available (run: python ml/build_embeddings.py --backend lsa); "
                        f"showing {'TF-IDF' if tfidf_ok else 'skill/experience/budget'} results instead.")
    elif mode == "tfidf" and not tfidf_ok:
        used = "semantic" if semantic_ok else "basic"
        warnings.append("The TF-IDF model is not trained (run: python ml/train_model.py); "
                        f"showing {'semantic' if semantic_ok else 'skill/experience/budget'} results instead.")
    elif mode == "hybrid":
        if not semantic_ok and not tfidf_ok:
            used = "basic"
            warnings.append("Neither embeddings nor the TF-IDF model are available; the score uses skills, experience and budget only.")
        elif not semantic_ok:
            used = "hybrid_no_semantic"
            warnings.append("Semantic embeddings are not available; the hybrid score is computed without them.")
        elif not tfidf_ok:
            used = "hybrid_no_tfidf"
            warnings.append("The TF-IDF model is not trained; the hybrid score is computed without it.")
    return mode, used


def _weights_for(mode_used):
    if mode_used == "tfidf":
        return {"tfidf": 1.0}
    if mode_used == "semantic":
        return {"semantic": 1.0}
    return dict(HYBRID_WEIGHTS)


# ---------------------------------------------------------------------------
# Scoring pieces (pure)
# ---------------------------------------------------------------------------
def combine(components, weights):
    """Weighted average over available components. Returns (score 0-1 or None, {name: re-scaled weight})."""
    avail = {n: s for n, s in components.items() if s is not None and weights.get(n, 0) > 0}
    total = sum(weights[n] for n in avail)
    if not avail or total <= 0:
        return None, {}
    used = {n: weights[n] / total for n in avail}
    return min(1.0, max(0.0, sum(used[n] * avail[n] for n in avail))), used


def semantic_score(cosine, backend):
    if cosine is None:
        return None
    return float(min(1.0, max(0.0, cosine / SEMANTIC_FULL.get(backend, 0.8))))


def budget_score(budget, budget_type, budget_currency, freelancer):
    """Currency-aware: 1.0 if the rate fits the hourly budget, falling to 0 at twice the budget. None when not comparable."""
    if str(budget_type or "").upper() != "HOURLY":
        return None
    amount, rate = rs._positive_number(budget), rs._positive_number((freelancer or {}).get("hourly_rate"))
    if amount is None or rate is None:
        return None
    amount = to_default_currency(amount, budget_currency)        # freelancer rates are in DEFAULT_CURRENCY
    ratio = rate / amount
    return 1.0 if ratio <= 1.0 else max(0.0, 1.0 - (ratio - 1.0))


def _eligible(mode_used, skills, tfidf_sim, sem_cos, backend):
    matched = bool(skills and skills.get("matching_skills"))
    tf_ok = tfidf_sim is not None and tfidf_sim >= rs.MIN_TEXT_SIM
    sem_ok = sem_cos is not None and sem_cos >= MIN_SEMANTIC.get(backend, 0.3)
    if mode_used == "tfidf":
        return tf_ok
    if mode_used == "semantic":
        return sem_ok
    return matched or tf_ok or sem_ok


def _assemble(raw, mode_used, backend, affinity=None, personalise=False):
    """raw = {name: (score or None, raw_value)} -> (final score, components dict, boost)."""
    weights = _weights_for(mode_used)
    score, used = combine({n: v[0] for n, v in raw.items()}, weights)
    if score is None:
        return None, {}, 0.0
    comps = {n: {"score": round(raw[n][0], 4), "raw": None if raw[n][1] is None else round(float(raw[n][1]), 4),
                 "weight": round(used[n], 4), "points": round(used[n] * raw[n][0] * 100, 2)} for n in used}
    boost = PERSONAL_BOOST_MAX * affinity if (personalise and mode_used.startswith("hybrid") and affinity) else 0.0
    return min(1.0, score + boost), comps, boost


def _reasons(rec):
    out = []
    comps = rec.get("components") or {}
    if rec.get("matching_skills"):
        total = len(rec["matching_skills"]) + len(rec.get("missing_skills") or [])
        out.append(f"Matches {len(rec['matching_skills'])} of {total} required skills ({', '.join(rec['matching_skills'][:5])}).")
    if "semantic" in comps and comps["semantic"]["raw"] is not None:
        out.append(f"The wording is close in meaning (embedding similarity {comps['semantic']['raw']:.2f}, backend {rec.get('backend')}).")
    if "tfidf" in comps and comps["tfidf"]["raw"] is not None:
        out.append(f"It shares important words with your profile (TF-IDF cosine {comps['tfidf']['raw']:.2f}).")
    if "experience" in comps:
        out.append("Your experience fits the level asked for." if comps["experience"]["score"] >= 0.999
                   else "Your experience is below the level asked for.")
    if "budget" in comps:
        out.append("The hourly budget covers your rate." if comps["budget"]["score"] >= 0.999
                   else "The hourly budget is below your rate.")
    p = rec.get("personalisation") or {}
    if p.get("boost"):
        out.append(f"Boosted by +{p['boost'] * 100:.1f} points because it resembles projects you saved or applied to.")
    if rec.get("cold_start"):
        out = [rec.get("cold_reason") or "Popular or recent; not personalised."]
    return out


def explain(rec):
    """Component breakdown + weights + plain-language reasons for one recommendation produced by this module."""
    rec = rec or {}
    comps = rec.get("components") or {}
    rows = []
    for name in COMPONENTS:
        if name in comps:
            c = comps[name]
            rows.append({"name": name, "label": LABELS[name], "score": c["score"], "percent": round(c["score"] * 100),
                         "raw": c["raw"], "weight": c["weight"], "points": c["points"], "available": True})
        else:
            rows.append({"name": name, "label": LABELS[name], "score": None, "percent": None, "raw": None,
                         "weight": 0.0, "points": 0.0, "available": False})
    boost = float((rec.get("personalisation") or {}).get("boost") or 0.0)
    total = min(100.0, sum(r["points"] for r in rows) + boost * 100)
    return {"components": rows, "weights": {r["name"]: r["weight"] for r in rows if r["available"]},
            "default_weights": dict(HYBRID_WEIGHTS), "personalisation": rec.get("personalisation") or {"boost": 0.0},
            "boost_points": round(boost * 100, 2), "total_percent": round(total, 1),
            "mode_used": rec.get("mode_used"), "backend": rec.get("backend"), "cold_start": bool(rec.get("cold_start")),
            "reasons": _reasons(rec) if not rec.get("reasons") else rec["reasons"],
            "formula": "score = sum(weight x component) over available components (weights re-scaled to 1) + personalisation boost (max 10 points)"}


# ---------------------------------------------------------------------------
# Personalisation inputs
# ---------------------------------------------------------------------------
def _interest(db, user_oid, embedder):
    """Interest profile from applications + saved items: skills and (optional) a unit-length centroid embedding."""
    items = []        # (weight, text, skills)
    applied = [d.get("project_id") for d in db.applications.find({"freelancer_id": user_oid}, {"project_id": 1}).limit(100)]
    saved = list(db.saved_projects.find({"$or": [{"user_id": user_oid}, {"freelancer_id": user_oid}]}).limit(100))
    pids = [p for p in applied if p] + [s.get("project_id") for s in saved if s.get("project_id")]
    projects = {p["_id"]: p for p in db.projects.find({"_id": {"$in": pids}}, {"title": 1, "description": 1, "required_skills": 1})} if pids else {}
    for pid in applied:
        if pid in projects:
            items.append((APPLIED_WEIGHT, rs.project_text(projects[pid]), projects[pid].get("required_skills") or []))
    job_ids = [s.get("job_id") for s in saved if s.get("job_id")]
    jobs = {}
    if job_ids:
        job_oids = [j for j in (to_oid(str(x)) for x in job_ids) if j]
        for d in db.ml_processed_jobs.find({"source_id": {"$in": job_oids}}, {"source_id": 1, "processed_text": 1, "listed_skills": 1}):
            jobs[d["source_id"]] = d
    for s in saved:
        if s.get("project_id") in projects:
            p = projects[s["project_id"]]
            items.append((SAVED_WEIGHT, rs.project_text(p), p.get("required_skills") or []))
        elif s.get("job_id") is not None:
            d = jobs.get(to_oid(str(s["job_id"])))
            if d:
                items.append((SAVED_WEIGHT, d.get("processed_text") or "", d.get("listed_skills") or []))
    result = {"n_applied": len([p for p in applied if p in projects]), "n_saved": len(saved), "skills": set(),
              "centroid": None, "applied_ids": {p for p in applied if p}}
    if not items:
        return result
    result["skills"] = {str(s).lower() for _, _, skills in items for s in skills}
    if embedder is not None:
        texts = [t for _, t, _ in items]
        weights = np.array([w for w, _, _ in items], dtype=np.float32)
        try:
            vectors = embedder.embed(texts)
            valid = np.linalg.norm(vectors, axis=1) > 0
            if valid.any():
                centroid = (vectors[valid] * weights[valid, None]).sum(axis=0)
                result["centroid"] = emb.l2_normalize(centroid)
        except Exception:
            logger.exception("Could not embed interest history")
    return result


def _affinity(interest, vector, backend, skills):
    """0-1 similarity of a candidate to the freelancer's interest, or None when there is no history."""
    if not interest or not (interest["n_applied"] or interest["n_saved"]):
        return None
    if interest["centroid"] is not None and vector is not None and np.linalg.norm(vector) > 0:
        return float(min(1.0, max(0.0, float(np.dot(interest["centroid"], vector)) / SEMANTIC_FULL.get(backend, 0.8))))
    mine = {str(s).lower() for s in (skills or [])}
    if mine and interest["skills"]:
        return len(mine & interest["skills"]) / len(mine | interest["skills"])
    return None


def _personal_info(interest, affinity, boost):
    n = (interest or {}).get("n_applied", 0), (interest or {}).get("n_saved", 0)
    return {"applied_used": n[0], "saved_used": n[1], "affinity": None if affinity is None else round(affinity, 4),
            "boost": round(boost, 4)}


# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------
def _envelope(kind, mode, source=None, k=10):
    return {"kind": kind, "source": source, "k": k, "mode_requested": mode if mode in MODES else "hybrid", "mode_used": None,
            "backend": None, "semantic_available": False, "tfidf_available": False, "cold_start": False,
            "profile_ready": True, "total_candidates": 0, "recommendations": [], "warnings": [],
            "weights": {}, "personalisation_used": False, "generated_at": utcnow().isoformat(timespec="seconds"),
            "cached": False, "elapsed_ms": 0}


def _finish(result, ranked, k, started, mode_used, backend, weights=None):
    for i, rec in enumerate(ranked, 1):
        rec["rank"] = i
        rec["mode_used"], rec["backend"] = mode_used, backend if mode_used not in ("tfidf", "basic") else None
        rec["match_percent"] = round(rec["score"] * 100)
        rec["reasons"] = _reasons(rec)
    result["recommendations"] = ranked[:k]
    result["mode_used"] = mode_used
    result["backend"] = backend if mode_used not in ("tfidf", "basic") else None
    result["weights"] = weights or _weights_for(mode_used)
    import time
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result


def _sort_key(rec):
    return (-rec["score"], -len(rec.get("matching_skills") or []), (rec.get("title") or "").lower(), str(rec.get("id")))


def _clip_k(k):
    try:
        return max(1, min(int(k), MAX_K))
    except (TypeError, ValueError):
        return 10


# ---------------------------------------------------------------------------
# Freelancer -> projects / jobs
# ---------------------------------------------------------------------------
def recommend_projects_for_freelancer(user_id, k=10, mode="hybrid", source="projects", db=None, use_cache=True):
    """
    Recommendations for ONE freelancer. source "projects" = open platform projects, "jobs" = dataset postings.
    Returns an envelope dict: recommendations (each with score, match_percent, components, reasons, personalisation),
    mode_requested / mode_used / backend / warnings / cold_start / profile_ready / weights.
    """
    import time
    started = time.perf_counter()
    db = db if db is not None else get_db()
    k, source = _clip_k(k), ("jobs" if source == "jobs" else "projects")
    result = _envelope("freelancer_to_" + ("job" if source == "jobs" else "project"), mode, source, k)
    oid = to_oid(str(user_id)) if not isinstance(user_id, ObjectId) else user_id
    freelancer = frs.load_freelancer(db, oid) if oid else None
    if freelancer is None or not frs.profile_is_ready(freelancer):
        result["profile_ready"] = False
        cold = recommend_for_cold_start(user_id, k, db=db, source=source)
        cold["mode_requested"] = result["mode_requested"]
        return cold

    profile_text = prepare_profile_text(freelancer)
    key = ("f", str(oid), source, k, result["mode_requested"], emb.text_hash(profile_text + "|" + json.dumps(
        [freelancer.get("skills"), freelancer.get("hourly_rate"), freelancer.get("experience_years")], default=str)),
        bool(Config.SEMANTIC_ENABLED), Config.EMBEDDING_BACKEND)
    if use_cache:
        hit = _cache.get(key)
        if hit is not None:
            hit = copy.deepcopy(hit)
            hit["cached"] = True
            return hit

    model = _tfidf_model()
    result["tfidf_available"] = model is not None
    try:
        if source == "jobs":
            result = _jobs(db, freelancer, oid, profile_text, result, model, started)
        else:
            result = _platform_projects(db, freelancer, oid, profile_text, result, model, started)
    except Exception:
        logger.exception("Hybrid recommendation failed for %s", user_id)
        result["warnings"].append("Recommendations could not be computed right now.")
        result["mode_used"] = result["mode_used"] or "basic"
        return result
    if use_cache:
        _cache.set(key, copy.deepcopy(result))
    return result


def _platform_projects(db, freelancer, oid, profile_text, result, model, started):
    embedder = _embedder()
    result["semantic_available"] = embedder is not None
    mode, used = _resolve_mode(result["mode_requested"], embedder is not None, model is not None, result["warnings"])
    applied = frs.applied_project_ids(db, oid)
    projects = [p for p in frs.load_open_projects(db, exclude_ids=applied)]
    result["total_candidates"] = len(projects)
    backend = embedder.backend if embedder is not None and used not in ("tfidf", "basic") else None
    if not projects:
        return _finish(result, [], result["k"], started, used, backend)

    texts = {str(p["_id"]): rs.project_text(p) for p in projects}
    tf = frs.batch_project_text_similarity(freelancer, projects, model) if model is not None else [rs._text_result(None)] * len(projects)
    sem_cos = [None] * len(projects)
    vectors = None
    interest = _interest(db, oid, embedder) if used.startswith("hybrid") else None
    if embedder is not None and used != "tfidf":
        qv = embedder.embed([profile_text])[0]
        if np.linalg.norm(qv) > 0:
            vectors, stats = emb.cached_embeddings(db, embedder, "project", [(str(p["_id"]), texts[str(p["_id"])]) for p in projects])
            sem_cos = [float(v @ qv) if np.linalg.norm(v) > 0 else None for v in vectors]
            result["cache"] = stats
        else:
            result["warnings"].append("Your profile text has no words the semantic model knows; semantic similarity is skipped.")
    ranked = []
    for i, p in enumerate(projects):
        skills = rs.calculate_skill_match(p, freelancer)
        sim = tf[i]["similarity"]
        if not _eligible(used, skills, sim, sem_cos[i], backend):
            continue
        raw = {"tfidf": (tf[i]["score"], sim), "semantic": (semantic_score(sem_cos[i], backend), sem_cos[i]),
               "skills": (skills["score"], skills["score"]), "experience": (rs.calculate_experience_score(p, freelancer),) * 2,
               "budget": (budget_score(p.get("budget"), p.get("budget_type"), Config.DEFAULT_CURRENCY, freelancer),) * 2}
        aff = _affinity(interest, None if vectors is None else vectors[i], backend, p.get("required_skills")) if interest else None
        score, comps, boost = _assemble(raw, used, backend, aff, True)
        if score is None:
            continue
        ranked.append({"id": str(p["_id"]), "kind": "project", "title": p.get("title"), "summary": frs.summarize(p.get("description")),
                       "category": p.get("category"), "required_skills": list(p.get("required_skills") or []),
                       "budget": rs._positive_number(p.get("budget")), "budget_type": p.get("budget_type"),
                       "currency": Config.DEFAULT_CURRENCY, "experience_level": p.get("experience_level"),
                       "score": round(score, 4), "components": comps,
                       "matching_skills": skills["matching_skills"], "missing_skills": skills["missing_skills"],
                       "personalisation": _personal_info(interest, aff, boost), "cold_start": False})
    result["personalisation_used"] = bool(interest and (interest["n_applied"] or interest["n_saved"]))
    ranked.sort(key=_sort_key)
    return _finish(result, ranked, result["k"], started, used, backend)


def _jobs(db, freelancer, oid, profile_text, result, model, started):
    embedder, store = _dataset_semantic()
    result["semantic_available"] = embedder is not None
    mode, used = _resolve_mode(result["mode_requested"], embedder is not None, model is not None, result["warnings"])
    backend = embedder.backend if embedder is not None and used not in ("tfidf", "basic") else None
    if used == "basic":
        result["warnings"].append("Dataset job recommendations need the TF-IDF model or semantic embeddings.")
        return _finish(result, [], result["k"], started, used, None)
    tf_q = None
    if model is not None and used != "semantic":
        q = model.transform(profile_text)
        tf_q = q if q.nnz else None
    sem_q = None
    if embedder is not None and used != "tfidf":
        v = embedder.embed([profile_text])[0]
        sem_q = v if np.linalg.norm(v) > 0 else None

    # --- retrieve candidates (chunked top-k / sparse product; never an n x n matrix) ---
    sem_hits = {}                                  # store id -> cosine
    if sem_q is not None and store is not None:
        idx, scores = emb.top_k_chunked(store.matrix, sem_q, k=JOB_POOL)
        sem_hits = {store.ids[int(i)]: float(s) for i, s in zip(idx, scores)}
    tf_hits = {}                                   # api _id (str) -> cosine
    if tf_q is not None:
        from ml.similarity import similar_to_text
        tf_hits = {n.job_id: float(n.score) for n in similar_to_text(model, profile_text, k=JOB_POOL)}

    kind = (store.meta.get("id_kind") if store is not None else None) or "source_id"
    api = {}
    if sem_hits:
        if kind == "external_id":
            for d in db.api_jobs.find({"external_id": {"$in": list(sem_hits)}}, _JOB_FIELDS):
                api[str(d["_id"])] = d
        else:
            oids = [o for o in (to_oid(s) for s in sem_hits) if o]
            for d in db.api_jobs.find({"_id": {"$in": oids}}, _JOB_FIELDS):
                api[str(d["_id"])] = d
    missing = [to_oid(j) for j in tf_hits if j not in api]
    if missing:
        for d in db.api_jobs.find({"_id": {"$in": [m for m in missing if m]}}, _JOB_FIELDS):
            api[str(d["_id"])] = d
    result["total_candidates"] = len(api)
    if not api:
        result["warnings"].append("No matching dataset postings were found (is the dataset imported and preprocessed?).")
        return _finish(result, [], result["k"], started, used, backend)

    def store_key(doc):
        return doc.get("external_id") if kind == "external_id" else str(doc["_id"])

    processed = {str(d["source_id"]): d for d in db.ml_processed_jobs.find(
        {"source_id": {"$in": [d["_id"] for d in api.values()]}}, {"source_id": 1, "listed_skills": 1, "category": 1, "cleaned_description": 1})}
    interest = _interest(db, oid, embedder) if used.startswith("hybrid") else None
    ranked = []
    for jid, doc in api.items():
        proc = processed.get(jid)
        if proc is None:
            continue
        sk = store_key(doc)
        row = store.index_of(sk) if store is not None else None
        vec = np.asarray(store.matrix[row], dtype=np.float32) if (row is not None and sem_q is not None) else None
        cos_s = sem_hits.get(sk) if sk in sem_hits else (float(vec @ sem_q) if vec is not None else None)
        cos_t = tf_hits.get(jid)
        if cos_t is None and tf_q is not None:
            r = model.index_of(jid)
            cos_t = float(model.matrix[r].multiply(tf_q).sum()) if r is not None else None
        project = frs.job_as_project(doc, proc)
        skills = rs.calculate_skill_match(project, freelancer)
        if not _eligible(used, skills, cos_t, cos_s, backend):
            continue
        tfs = None if cos_t is None else min(1.0, cos_t / TEXT_SIM_FULL)
        raw = {"tfidf": (tfs, cos_t), "semantic": (semantic_score(cos_s, backend), cos_s),
               "skills": (skills["score"], skills["score"]), "experience": (None, None),
               "budget": (budget_score(project["budget"], project["budget_type"], "USD", freelancer),) * 2}
        aff = _affinity(interest, vec, backend, project.get("required_skills")) if interest else None
        score, comps, boost = _assemble(raw, used, backend, aff, True)
        if score is None:
            continue
        jt = project["budget_type"]
        ranked.append({"id": jid, "kind": "job", "title": doc.get("title"),
                       "summary": frs.summarize(html.unescape(split_description(doc.get("description"))[0])),
                       "category": proc.get("category"), "required_skills": list(proc.get("listed_skills") or []),
                       "budget_label": frs.format_job_budget(jt, doc.get("hourly_low"), doc.get("hourly_high"), doc.get("budget")),
                       "currency": "USD", "country": doc.get("location"), "budget_type": jt,
                       "score": round(score, 4), "components": comps,
                       "matching_skills": skills["matching_skills"], "missing_skills": skills["missing_skills"],
                       "personalisation": _personal_info(interest, aff, boost), "cold_start": False})
    result["personalisation_used"] = bool(interest and (interest["n_applied"] or interest["n_saved"]))
    ranked.sort(key=_sort_key)
    return _finish(result, ranked, result["k"], started, used, backend)


_JOB_FIELDS = {"title": 1, "description": 1, "location": 1, "is_hourly": 1, "hourly_low": 1, "hourly_high": 1,
               "budget": 1, "published_date": 1, "external_id": 1}


# ---------------------------------------------------------------------------
# Client -> freelancers
# ---------------------------------------------------------------------------
def recommend_freelancers_for_project(project_id, k=10, mode="hybrid", db=None, use_cache=True):
    """Freelancers for ONE project (authorisation is the caller's job). Same envelope; recommendation kind 'freelancer'."""
    import time
    started = time.perf_counter()
    db = db if db is not None else get_db()
    k = _clip_k(k)
    result = _envelope("project_to_freelancer", mode, None, k)
    oid = to_oid(str(project_id)) if not isinstance(project_id, ObjectId) else project_id
    project = db.projects.find_one({"_id": oid}) if oid else None
    if project is None:
        result["warnings"].append("Project not found.")
        result["mode_used"] = "basic"
        return result
    ptext = rs.project_text(project)
    key = ("p", str(oid), k, result["mode_requested"], emb.text_hash(ptext + json.dumps(
        [project.get("required_skills"), project.get("budget")], default=str)), bool(Config.SEMANTIC_ENABLED), Config.EMBEDDING_BACKEND)
    if use_cache:
        hit = _cache.get(key)
        if hit is not None:
            hit = copy.deepcopy(hit)
            hit["cached"] = True
            return hit
    model = _tfidf_model()
    embedder = _embedder()
    result["tfidf_available"], result["semantic_available"] = model is not None, embedder is not None
    mode_req, used = _resolve_mode(result["mode_requested"], embedder is not None, model is not None, result["warnings"])
    backend = embedder.backend if embedder is not None and used not in ("tfidf", "basic") else None
    candidates = rs.load_candidates(db)
    result["total_candidates"] = len(candidates)
    if not candidates or not ptext:
        return _finish(result, [], k, started, used, backend)
    tf = rs.batch_text_similarity(project, candidates, model) if model is not None else [rs._text_result(None)] * len(candidates)
    sem = [None] * len(candidates)
    if embedder is not None and used != "tfidf":
        qv = embedder.embed([ptext])[0]
        if np.linalg.norm(qv) > 0:
            items = [(str(c["user_id"]), prepare_profile_text(c)) for c in candidates]
            vectors, stats = emb.cached_embeddings(db, embedder, "freelancer", items)
            sem = [float(v @ qv) if np.linalg.norm(v) > 0 else None for v in vectors]
            result["cache"] = stats
    ranked = []
    for i, f in enumerate(candidates):
        skills = rs.calculate_skill_match(project, f)
        sim = tf[i]["similarity"]
        if not _eligible(used, skills, sim, sem[i], backend):
            continue
        raw = {"tfidf": (tf[i]["score"], sim), "semantic": (semantic_score(sem[i], backend), sem[i]),
               "skills": (skills["score"], skills["score"]), "experience": (rs.calculate_experience_score(project, f),) * 2,
               "budget": (budget_score(project.get("budget"), project.get("budget_type"), Config.DEFAULT_CURRENCY, f),) * 2}
        score, comps, _ = _assemble(raw, used, backend)
        if score is None:
            continue
        ranked.append({"id": str(f["user_id"]), "kind": "freelancer", "title": f.get("name"),
                       "subtitle": f.get("professional_title"), "summary": frs.summarize(f.get("bio")),
                       "skills": list(f.get("skills") or []), "hourly_rate": rs._positive_number(f.get("hourly_rate")),
                       "experience_years": rs._positive_number(f.get("experience_years")),
                       "score": round(score, 4), "components": comps, "matching_skills": skills["matching_skills"],
                       "missing_skills": skills["missing_skills"], "personalisation": {"boost": 0.0}, "cold_start": False})
    ranked.sort(key=_sort_key)
    _finish(result, ranked, k, started, used, backend)
    if use_cache:
        _cache.set(key, copy.deepcopy(result))
    return result


# ---------------------------------------------------------------------------
# Cold start
# ---------------------------------------------------------------------------
def recommend_for_cold_start(user_id, k=10, db=None, source="projects"):
    """Popular + recent suggestions for a user with an empty profile. Labelled cold_start=True; not personalised."""
    import time
    started = time.perf_counter()
    db = db if db is not None else get_db()
    k = _clip_k(k)
    result = _envelope("cold_start", "popular", source, k)
    result.update(cold_start=True, profile_ready=False)
    result["warnings"].append("Your profile is empty, so these are popular / recent suggestions, not matches. "
                              "Add skills and a short bio to get personalised recommendations.")
    oid = to_oid(str(user_id)) if user_id and not isinstance(user_id, ObjectId) else user_id
    recs = []
    if source == "jobs":
        docs = list(db.api_jobs.find({}, _JOB_FIELDS).sort("published_date", -1).limit(k))
        for d in docs:
            jt = "HOURLY" if d.get("is_hourly") is True else "FIXED" if d.get("is_hourly") is False else None
            recs.append({"id": str(d["_id"]), "kind": "job", "title": d.get("title"),
                         "summary": frs.summarize(html.unescape(split_description(d.get("description"))[0])),
                         "budget_label": frs.format_job_budget(jt, d.get("hourly_low"), d.get("hourly_high"), d.get("budget")),
                         "currency": "USD", "required_skills": [], "score": 0.0, "components": {},
                         "cold_reason": "One of the most recent postings in the dataset.", "cold_start": True,
                         "matching_skills": [], "missing_skills": [], "personalisation": {"boost": 0.0}})
        result["total_candidates"] = len(docs)
    else:
        applied = frs.applied_project_ids(db, oid) if oid else set()
        projects = frs.load_open_projects(db, exclude_ids=applied)
        counts = {}
        for d in db.applications.aggregate([{"$group": {"_id": "$project_id", "n": {"$sum": 1}}}]):
            counts[d["_id"]] = d["n"]
        def _ts(p):
            c = p.get("created_at")
            return c.timestamp() if isinstance(c, datetime) else 0.0
        projects.sort(key=lambda p: (-counts.get(p["_id"], 0), -_ts(p)))
        result["total_candidates"] = len(projects)
        for p in projects[:k]:
            n = counts.get(p["_id"], 0)
            recs.append({"id": str(p["_id"]), "kind": "project", "title": p.get("title"), "summary": frs.summarize(p.get("description")),
                         "category": p.get("category"), "required_skills": list(p.get("required_skills") or []),
                         "budget": rs._positive_number(p.get("budget")), "budget_type": p.get("budget_type"),
                         "currency": Config.DEFAULT_CURRENCY, "score": 0.0, "components": {}, "cold_start": True,
                         "cold_reason": f"Popular: {n} application{'s' if n != 1 else ''} so far." if n else "Recently posted.",
                         "matching_skills": [], "missing_skills": [], "personalisation": {"boost": 0.0}})
    result["recommendations"] = recs
    for i, r in enumerate(recs, 1):
        r.update(rank=i, match_percent=None, mode_used="cold_start", backend=None, reasons=[r["cold_reason"]])
    result["mode_used"] = "cold_start"
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result


# ---------------------------------------------------------------------------
# Notification helper (at most one per user per day)
# ---------------------------------------------------------------------------
def notify_new_recommendations(user_id, db=None):
    """Create a 'recommendation' notification with the top match; at most once per 24 h. Returns the id or None."""
    db = db if db is not None else get_db()
    oid = to_oid(str(user_id)) if not isinstance(user_id, ObjectId) else user_id
    if oid is None:
        return None
    since = utcnow() - NOTIFY_INTERVAL
    if db.notifications.find_one({"user_id": oid, "type": "recommendation", "meta.source": "hybrid_daily",
                                  "created_at": {"$gte": since}}):
        return None
    res = recommend_projects_for_freelancer(oid, k=3, mode="hybrid", source="projects", db=db, use_cache=False)
    if res.get("cold_start") or not res["recommendations"]:
        return None
    top = res["recommendations"][0]
    from services.notification_service import notify
    return notify(oid, "recommendation", f"New match: {top['title']}"[:160],
                  body=f"{len(res['recommendations'])} project(s) fit your profile, best match {top['match_percent']}%.",
                  link="/ai-recommendations/", meta={"source": "hybrid_daily", "top_id": top["id"]})


# ---------------------------------------------------------------------------
# Evaluation report access
# ---------------------------------------------------------------------------
def _read_report_file(path=None):
    path = path or REPORT_FILE
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def latest_semantic_report(db=None, path=None):
    """Newest stored semantic evaluation (database copy first, then the file in reports/). None if neither exists."""
    db = db if db is not None else get_db()
    try:
        row = db.evaluation_reports.find_one({"kind": REPORT_KIND}, sort=[("saved_at", -1)])
    except Exception:
        row = None
    if row:
        return row.get("report")
    return _read_report_file(path)


def save_semantic_report(path=None, db=None):
    """Copy reports/semantic_evaluation.json into `evaluation_reports` (kind='semantic', append-only). Returns the id."""
    report = _read_report_file(path)
    if report is None:
        return None
    db = db if db is not None else get_db()
    doc = {"kind": REPORT_KIND, "saved_at": utcnow(), "backends_run": report.get("backends_run", []),
           "proxy_evaluation": True, "report": report}      # no top-level generated_at: the Phase 13 page keeps its own latest report
    return str(db.evaluation_reports.insert_one(doc).inserted_id)
