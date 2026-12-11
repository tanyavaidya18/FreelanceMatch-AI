"""
Recommendation-model evaluation for FreelanceMatch (Phase 13).

WHAT IS MEASURED
----------------
Ranking quality of the two recommendation engines, with standard information-retrieval metrics:
Precision@K, Recall@K, F1@K, Mean Reciprocal Rank (MRR), catalogue coverage, plus a descriptive
look at the score distribution. Every number is computed from real data in the database when an
admin (or `python utils/run_evaluation.py`) runs the evaluation. Nothing in this file is a stored or
made-up result, and if there is too little data the report says so instead of printing numbers.

WHERE THE "RIGHT ANSWERS" COME FROM (relevance labels)
------------------------------------------------------
There is no explicit user feedback (no ratings, clicks or hires logged), so relevance is a PROXY taken
from the Phase 12 `applications` collection:

  * "applied"   - a freelancer applied to the project (any status, including later withdrawn).
                  Meaning: the freelancer found the project worth applying to.
  * "positive"  - the application was SHORTLISTED or ACCEPTED. Meaning: the client also judged the
                  freelancer a good fit. This is the stronger label and usually has very few rows.

Freelancer → Project: for each freelancer, the relevant projects are the ones they applied to.
Client → Freelancer:  for each project, the relevant freelancers are the ones who applied to it.

These are proxies, not ground truth: someone may apply to a poor match, or never see a great project.
Read the numbers as "how well does the ranking recover what people actually applied to", not as accuracy.

AVOIDING DATA LEAKAGE
---------------------
  * The engines never see applications. Scores come only from profile / project text, skills,
    experience, budget and category.
  * The TF-IDF model is fitted on the imported Upwork corpus (`ml_processed_jobs`), not on platform
    projects, freelancers or applications. The score weights are fixed constants, not learned from labels.
  * The evaluation calls the ranking functions DIRECTLY and does not use Phase 10's "hide projects the
    freelancer already applied to" filter - otherwise every relevant project would be impossible to recommend.
  * Nothing is written except one append-only report row in `evaluation_reports`. No recommendations
    are stored or replaced by an evaluation run.

TRAIN / VALIDATION / EVALUATION
-------------------------------
Nothing is trained or tuned on the labels, so there is no training split. Queries (freelancers, or
projects) are split deterministically by a hash into a VALIDATION part (default 30 %) and an
EVALUATION part (70 %). The headline numbers use the evaluation part only; the validation part is
reported separately so you can see how stable the metrics are, and is where any future tuning must be
done. "Pooled" (both parts) is shown as exploratory only.

BASELINE
--------
Each metric is shown next to the EXPECTED value of a random ranking of the same candidates
(computed analytically, no sampling), so a figure is never presented without a reference point.

KNOWN LIMITATIONS - repeated in every report
--------------------------------------------
Proxy labels; small data; freelancers may have discovered projects through the recommendation pages
(feedback loop); profiles may have changed since the application; cosine similarity is one input to
the score, not an accuracy measure.
"""

import hashlib
import logging
from datetime import datetime, timezone

from utils.db import get_db

logger = logging.getLogger(__name__)

DEFAULT_KS = (1, 3, 5, 10)
MIN_QUERIES = 5                  # fewer queries than this -> numbers are shown but flagged "not reliable"
VALIDATION_FRACTION = 0.3
SEED = 12
MAX_QUERIES = 200                # ranked per direction in one run (keeps memory and time bounded)
MAX_APPLICATIONS = 50000
SCORE_BINS = 10
REPORT_COLLECTION = "evaluation_reports"
POSITIVE_STATUSES = ("SHORTLISTED", "ACCEPTED")

LABELINGS = {
    "applied": "Relevant = the freelancer applied to the project (any status).",
    "positive": "Relevant = the application was shortlisted or accepted by the client.",
}
LIMITATIONS = [
    "Relevance labels are a proxy (applications), not explicit feedback. Applying is not the same as being a good match.",
    "No impressions or clicks are logged, so it is unknown which recommendations were actually seen.",
    "Freelancers may have found projects through the recommendation pages, which can inflate the metrics (feedback loop).",
    "Profiles and projects may have been edited after the application, so the engine ranks today's text, not the text at apply time.",
    "With few applications the metrics have very wide uncertainty; results flagged 'not reliable' must not be quoted as performance.",
    "Cosine similarity is one input to the weighted match score. It is a similarity, not an accuracy or a probability.",
    "The score weights are fixed by design; this report does not show that they are optimal.",
]


# ---------------------------------------------------------------------------
# Pure metric functions (no database) - unit-tested with hand-calculated values
# ---------------------------------------------------------------------------
def precision_at_k(ranked, relevant, k):
    """Hits in the top k divided by k (a list shorter than k is penalised, the usual convention)."""
    if k <= 0:
        return None
    return len(set(ranked[:k]) & set(relevant)) / k


def recall_at_k(ranked, relevant, k):
    """Hits in the top k divided by the number of relevant items; None when nothing is relevant."""
    relevant = set(relevant)
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)


def f1_score(precision, recall):
    if precision is None or recall is None or (precision + recall) == 0:
        return 0.0 if precision is not None and recall is not None else None
    return 2 * precision * recall / (precision + recall)


def reciprocal_rank(ranked, relevant):
    """1 / position of the first relevant item (positions start at 1); 0 if none is ranked."""
    relevant = set(relevant)
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def expected_random_precision(n, r, k):
    """Expected Precision@k when n candidates (r relevant) are ranked in random order."""
    if n <= 0 or r < 0 or r > n or k <= 0:
        return None
    return (min(k, n) * r / n) / k


def expected_random_recall(n, r, k):
    if n <= 0 or r <= 0 or r > n or k <= 0:
        return None
    return min(k, n) / n


def expected_random_mrr(n, r):
    """
    Expected reciprocal rank of the first relevant item when n candidates (r relevant) are in random order.
    P(first relevant at position i) = r / (n - i + 1) * P(none of the first i-1 is relevant).
    """
    if n <= 0 or r <= 0 or r > n:
        return None
    total, none_so_far = 0.0, 1.0
    for i in range(1, n - r + 2):
        remaining = n - i + 1
        total += none_so_far * r / remaining / i
        none_so_far *= (remaining - r) / remaining
    return total


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def histogram(values, bins=SCORE_BINS, low=0.0, high=1.0):
    """Counts per equal-width bin on [low, high]; a value equal to `high` goes in the last bin."""
    counts = [0] * bins
    width = (high - low) / bins
    for value in values:
        if value is None or value < low or value > high:
            continue
        counts[min(bins - 1, int((value - low) / width))] += 1
    return counts


def assign_split(key, validation_fraction=VALIDATION_FRACTION, seed=SEED):
    """Deterministic 'validation' / 'evaluation' assignment from a hash - the same id always lands in the same part."""
    digest = hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return "validation" if int(digest[:8], 16) % 1000 < validation_fraction * 1000 else "evaluation"


def catalog_coverage(queries, k):
    """Share of the candidate catalogue that appears in at least one top-k list."""
    if not queries:
        return None
    catalog = max(q["catalog_size"] for q in queries)
    if not catalog:
        return None
    shown = set()
    for q in queries:
        shown.update(q["ranked"][:k])
    return len(shown) / catalog


def evaluate_queries(queries, label, ks=DEFAULT_KS, min_queries=MIN_QUERIES):
    """
    Aggregate ranking metrics over `queries` for one relevance labelling.

    Each query is {"id", "ranked": [item ids best-first], "relevant": {label: set(ids)}, "catalog_size": n}.
    Queries with no relevant item for this label are skipped (recall is undefined for them).
    Returns {"n_queries", "reliable", "at_k": {str(k): {...}}, "mrr", "random_mrr"}.
    """
    usable = [q for q in queries if q["relevant"].get(label)]
    result = {"n_queries": len(usable), "reliable": len(usable) >= min_queries, "at_k": {}, "mrr": None,
              "random_mrr": None}
    if not usable:
        return result

    for k in ks:
        precisions, recalls, f1s, hits = [], [], [], []
        rand_p, rand_r, rand_f = [], [], []
        for q in usable:
            relevant, n = q["relevant"][label], q["catalog_size"]
            p, r = precision_at_k(q["ranked"], relevant, k), recall_at_k(q["ranked"], relevant, k)
            precisions.append(p)
            recalls.append(r)
            f1s.append(f1_score(p, r))
            hits.append(1.0 if set(q["ranked"][:k]) & relevant else 0.0)
            rp, rr = expected_random_precision(n, len(relevant), k), expected_random_recall(n, len(relevant), k)
            rand_p.append(rp)
            rand_r.append(rr)
            rand_f.append(f1_score(rp, rr))
        result["at_k"][str(k)] = {
            "precision": mean(precisions), "recall": mean(recalls), "f1": mean(f1s), "hit_rate": mean(hits),
            "random_precision": mean(rand_p), "random_recall": mean(rand_r), "random_f1": mean(rand_f),
        }
    result["mrr"] = mean(reciprocal_rank(q["ranked"], q["relevant"][label]) for q in usable)
    result["random_mrr"] = mean(expected_random_mrr(q["catalog_size"], len(q["relevant"][label])) for q in usable)
    return result


def split_results(queries, label, ks=DEFAULT_KS):
    """Metrics for the evaluation part (headline), the validation part, and both pooled (exploratory)."""
    parts = {
        "evaluation": [q for q in queries if q["split"] == "evaluation"],
        "validation": [q for q in queries if q["split"] == "validation"],
        "pooled": list(queries),
    }
    return {name: evaluate_queries(items, label, ks) for name, items in parts.items()}


def score_summary(queries):
    """
    Descriptive distribution of the engines' own scores over everything that was ranked:
    histograms, the mean score of applied-to items versus the rest, and how many queries got any result.
    This describes the scores; it does not measure accuracy.
    """
    match_scores, text_scores = [], []
    applied_scores, other_scores = [], []
    for q in queries:
        relevant = q["relevant"].get("applied", set())
        for item, score, text in zip(q["ranked"], q["scores"], q["text_scores"]):
            match_scores.append(score)
            if text is not None:
                text_scores.append(text)
            (applied_scores if item in relevant else other_scores).append(score)
    return {
        "match_score_histogram": histogram(match_scores),
        "text_similarity_histogram": histogram(text_scores),
        "match_score_mean": mean(match_scores),
        "text_similarity_mean": mean(text_scores),
        "scores_counted": len(match_scores),
        "mean_score_of_applied_items": mean(applied_scores),
        "mean_score_of_other_items": mean(other_scores),
        "queries_ranked": len(queries),
        "queries_with_no_recommendations": sum(1 for q in queries if not q["ranked"]),
    }


# ---------------------------------------------------------------------------
# Data preparation (reads the database)
# ---------------------------------------------------------------------------
def _sample_order(ids, priority, max_queries, seed):
    """Deterministic order: ids with labels first, then the rest, each ordered by hash; cut at max_queries."""
    def key(i):
        return hashlib.sha1(f"{seed}:order:{i}".encode("utf-8")).hexdigest()
    ordered = sorted((i for i in ids if i in priority), key=key) + sorted((i for i in ids if i not in priority), key=key)
    return ordered[:max_queries]


def _relevance_by(applications, group_field, item_field):
    """{group id: {"applied": set(item ids), "positive": set(item ids)}} built from application rows."""
    out = {}
    for app in applications:
        group, item = app.get(group_field), app.get(item_field)
        if group is None or item is None:
            continue
        entry = out.setdefault(str(group), {"applied": set(), "positive": set()})
        entry["applied"].add(str(item))
        if app.get("status") in POSITIVE_STATUSES:
            entry["positive"].add(str(item))
    return out


def _direction_report(label, queries, catalog_size, unrankable, ks):
    return {
        "label": label,
        "catalog_size": catalog_size,
        "queries_ranked": len(queries),
        "relevant_not_rankable": unrankable,
        "labelings": {name: {"description": text, "splits": split_results(queries, name, ks)}
                      for name, text in LABELINGS.items()},
        "coverage": {str(k): catalog_coverage(queries, k) for k in ks},
        "scores": score_summary(queries),
    }


def evaluate_freelancer_to_project(db, applications, model, ks, max_queries, validation_fraction, seed):
    """Phase 10 engine: for each freelancer, rank every OPEN project and compare with what they applied to."""
    import services.freelancer_recommendation_service as fs
    import services.recommendation_service as rs

    relevance = _relevance_by(applications, "freelancer_id", "project_id")
    projects = fs.load_open_projects(db)                       # NOTE: nothing is excluded for "already applied"
    catalog = {str(p["_id"]) for p in projects}
    freelancers = {str(f["user_id"]): f for f in db.freelancers.find({}, fs._FREELANCER_FIELDS).limit(rs.MAX_CANDIDATES)
                   if f.get("user_id")}
    order = _sample_order(list(freelancers), set(relevance), max_queries, seed)

    queries, unrankable = [], 0
    for uid in order:
        ranked, _ = fs.rank_projects(freelancers[uid], projects, model)
        rel = relevance.get(uid, {"applied": set(), "positive": set()})
        unrankable += len(rel["applied"] - catalog)
        queries.append({
            "id": uid, "ranked": [r["project_id"] for r in ranked], "scores": [r["match_score"] for r in ranked],
            "text_scores": [r["text_similarity"] for r in ranked], "catalog_size": len(catalog),
            "relevant": {name: rel[name] & catalog for name in LABELINGS},
            "split": assign_split(uid, validation_fraction, seed),
        })
    return _direction_report("Freelancer → Project (Phase 10 engine)", queries, len(catalog), unrankable, ks)


def evaluate_client_to_freelancer(db, applications, model, ks, max_queries, validation_fraction, seed):
    """Phase 9 engine: for each project, rank every freelancer and compare with who applied."""
    import services.recommendation_service as rs

    relevance = _relevance_by(applications, "project_id", "freelancer_id")
    candidates = rs.load_candidates(db)
    catalog = {str(c["user_id"]) for c in candidates}
    project_ids = [p["_id"] for p in db.projects.find({}, {"_id": 1}).limit(rs.MAX_CANDIDATES)]
    by_id = {str(pid): pid for pid in project_ids}
    order = _sample_order(list(by_id), set(relevance), max_queries, seed)
    documents = {str(p["_id"]): p for p in db.projects.find({"_id": {"$in": [by_id[i] for i in order]}})}

    queries, unrankable = [], 0
    for pid in order:
        ranked, _ = rs.rank_freelancers(documents[pid], candidates, model)
        rel = relevance.get(pid, {"applied": set(), "positive": set()})
        unrankable += len(rel["applied"] - catalog)
        queries.append({
            "id": pid, "ranked": [r["freelancer_id"] for r in ranked], "scores": [r["match_score"] for r in ranked],
            "text_scores": [r["text_similarity"] for r in ranked], "catalog_size": len(catalog),
            "relevant": {name: rel[name] & catalog for name in LABELINGS},
            "split": assign_split(pid, validation_fraction, seed),
        })
    return _direction_report("Client → Freelancer (Phase 9 engine)", queries, len(catalog), unrankable, ks)


def run_evaluation(db=None, model=None, load_model=True, ks=DEFAULT_KS, max_queries=MAX_QUERIES,
                   validation_fraction=VALIDATION_FRACTION, seed=SEED):
    """
    Run the whole evaluation and return the report dict (not saved - see save_report()).
    `model` may be passed in (tests); otherwise the saved TF-IDF model is loaded if it exists, and the
    report records whether text similarity was part of the scores.
    """
    import services.recommendation_service as rs

    db = db if db is not None else get_db()
    warning = None
    if model is None and load_model:
        model, warning = rs._get_text_model()

    applications = list(db.applications.find({}, {"project_id": 1, "freelancer_id": 1, "status": 1}).limit(MAX_APPLICATIONS))
    status_counts = {}
    for app in applications:
        name = str(app.get("status"))                       # BSON keys must be strings
        status_counts[name] = status_counts.get(name, 0) + 1

    report = {
        "generated_at": datetime.now(timezone.utc),
        "ks": [str(k) for k in ks],
        "settings": {"max_queries_per_direction": max_queries, "validation_fraction": validation_fraction,
                     "seed": seed, "min_queries_for_reliable_numbers": MIN_QUERIES},
        "text_model": ({"used": True, "documents": model.n_documents, "features": model.n_features,
                        "trained_at": model.metadata.get("created_at")} if model is not None
                       else {"used": False, "note": warning or "TF-IDF model not loaded; scores use the other signals only."}),
        "data": {"applications_total": len(applications), "applications_by_status": status_counts,
                 "freelancers": db.freelancers.count_documents({}), "projects": db.projects.count_documents({}),
                 "open_projects": db.projects.count_documents({"status": "OPEN"})},
        "preparation": [
            "Relevance labels come from the applications collection (proxy labels, see definitions).",
            "Queries are freelancers (Freelancer → Project) or projects (Client → Freelancer); those with labels are ranked first, up to the cap.",
            "Each query is ranked by the real engine functions, offline, without hiding already-applied items and without storing anything.",
            "Queries are split by a deterministic hash into validation and evaluation parts; no model parameter is learned from the labels.",
            "Queries with no relevant item for a label are skipped for that label (recall is undefined).",
            "Metrics are shown next to the expected value of a random ranking of the same candidates.",
        ],
        "definitions": {
            "precision_at_k": "hits in the top K ÷ K",
            "recall_at_k": "hits in the top K ÷ number of relevant items",
            "f1_at_k": "harmonic mean of the two, averaged over queries",
            "mrr": "mean of 1 ÷ rank of the first relevant item (0 if it is not ranked)",
            "coverage": "share of all candidates that appear in at least one top-K list",
            "hit_rate": "share of queries with at least one relevant item in the top K",
        },
        "limitations": LIMITATIONS,
        "freelancer_to_project": evaluate_freelancer_to_project(db, applications, model, ks, max_queries, validation_fraction, seed),
        "client_to_freelancer": evaluate_client_to_freelancer(db, applications, model, ks, max_queries, validation_fraction, seed),
    }
    return report


# ---------------------------------------------------------------------------
# Storing and reading reports (append-only)
# ---------------------------------------------------------------------------
def save_report(report, db=None):
    """Insert the report as one new document in `evaluation_reports`. Never updates or deletes anything."""
    db = db if db is not None else get_db()
    return str(db[REPORT_COLLECTION].insert_one(dict(report)).inserted_id)


def latest_report(db=None):
    db = db if db is not None else get_db()
    return db[REPORT_COLLECTION].find_one(sort=[("generated_at", -1)])


# ---------------------------------------------------------------------------
# Markdown rendering (used by utils/run_evaluation.py)
# ---------------------------------------------------------------------------
def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _split_table(result, ks):
    lines = [f"Queries used: **{result['n_queries']}**" + ("" if result["reliable"] else
             f" - ⚠ fewer than {MIN_QUERIES}, **not reliable**"), ""]
    if not result["n_queries"]:
        return lines + ["_No queries with relevant items - no metrics computed._", ""]
    lines += ["| K | Precision@K | (random) | Recall@K | (random) | F1@K | (random) | Hit rate |", "|---|---|---|---|---|---|---|---|"]
    for k in ks:
        row = result["at_k"][str(k)]
        lines.append(f"| {k} | {_fmt(row['precision'])} | {_fmt(row['random_precision'])} | {_fmt(row['recall'])} | "
                     f"{_fmt(row['random_recall'])} | {_fmt(row['f1'])} | {_fmt(row['random_f1'])} | {_fmt(row['hit_rate'])} |")
    lines += ["", f"MRR: **{_fmt(result['mrr'])}** (random ranking expectation: {_fmt(result['random_mrr'])})", ""]
    return lines


def render_markdown(report):
    """A readable copy of the report. It contains only numbers computed in this run."""
    ks = report["ks"]
    out = ["# FreelanceMatch - Recommendation Model Evaluation", "",
           f"Generated: {report['generated_at']:%Y-%m-%d %H:%M} UTC", ""]
    tm = report["text_model"]
    out += ["## Setup", "",
            f"- Text model (TF-IDF): {'used (' + str(tm['documents']) + ' documents, ' + str(tm['features']) + ' features)' if tm['used'] else 'NOT used - ' + tm['note']}",
            f"- Applications in database: {report['data']['applications_total']} {report['data']['applications_by_status']}",
            f"- Freelancers: {report['data']['freelancers']}, projects: {report['data']['projects']} (open: {report['data']['open_projects']})",
            f"- Settings: {report['settings']}", "", "### How the evaluation data was prepared", ""]
    out += [f"{i}. {step}" for i, step in enumerate(report["preparation"], start=1)]
    out += ["", "### Metric definitions", ""] + [f"- **{k}**: {v}" for k, v in report["definitions"].items()]
    for key in ("freelancer_to_project", "client_to_freelancer"):
        d = report[key]
        out += ["", f"## {d['label']}", "",
                f"Candidates ranked per query: {d['catalog_size']} - queries ranked: {d['queries_ranked']} - "
                f"relevant items that could not be ranked (closed/removed): {d['relevant_not_rankable']}", ""]
        for name, labeling in d["labelings"].items():
            out += [f"### Labelling `{name}` - {labeling['description']}", ""]
            for split, title in (("evaluation", "Evaluation split (headline)"), ("validation", "Validation split"),
                                 ("pooled", "Pooled (exploratory only)")):
                out += [f"**{title}**", ""] + _split_table(labeling["splits"][split], ks)
        out += ["### Coverage", "", "| K | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks),
                "| Catalogue coverage | " + " | ".join(_fmt(d["coverage"][k]) for k in ks) + " |", ""]
        s = d["scores"]
        out += ["### Score distribution (descriptive - not accuracy)", "",
                f"- Scores counted: {s['scores_counted']}, mean match score: {_fmt(s['match_score_mean'])}, "
                f"mean text similarity: {_fmt(s['text_similarity_mean'])}",
                f"- Mean score of items people applied to: {_fmt(s['mean_score_of_applied_items'])} vs all other ranked items: {_fmt(s['mean_score_of_other_items'])}",
                f"- Queries that received no recommendation at all: {s['queries_with_no_recommendations']} of {s['queries_ranked']}",
                f"- Match-score histogram (10 bins, 0-100 %): {s['match_score_histogram']}", ""]
    out += ["## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart data for the admin evaluation page
# ---------------------------------------------------------------------------
def build_chart_payload(report):
    """
    Chart.js data for a stored report: Precision@K / Recall@K of the evaluation split (with the random
    baseline next to them) and the match-score histogram, per direction. A chart whose values are all
    zero or missing is drawn as an empty state by static/js/analytics.js.
    """
    charts = {}
    if not report:
        return charts
    ks = report["ks"]
    for key, short in (("freelancer_to_project", "f2p"), ("client_to_freelancer", "c2f")):
        direction = report[key]
        split = direction["labelings"]["applied"]["splits"]["evaluation"]
        rows = [split["at_k"].get(k) for k in ks] if split["n_queries"] else []

        def column(name):
            return [round(row[name], 4) if row and row[name] is not None else 0 for row in rows]

        charts[f"{short}Metrics"] = {
            "type": "bar", "format": "percent", "labels": [f"K={k}" for k in ks] if rows else [],
            "datasets": [{"label": "Precision@K", "data": column("precision")},
                         {"label": "Random precision", "data": column("random_precision")},
                         {"label": "Recall@K", "data": column("recall")},
                         {"label": "Random recall", "data": column("random_recall")}] if rows else []}
        from services.analytics_service import SCORE_LABELS
        charts[f"{short}Scores"] = {
            "type": "bar", "labels": SCORE_LABELS,
            "datasets": [{"label": "Ranked items", "data": direction["scores"]["match_score_histogram"]}]}
    return charts
