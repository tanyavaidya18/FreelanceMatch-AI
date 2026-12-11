"""
Admin analytics for FreelanceMatch (Phase 13).

EVERY number here is computed from the live MongoDB collections with aggregation queries - nothing
is invented, estimated or cached between requests. When a collection is empty the functions return
zeros / empty lists and the pages show an empty state; they never fall back to sample data.

READ-ONLY: this module only reads `users`, `freelancers`, `clients`, `projects`, `applications`
and `recommendations`. It never writes, and it never touches `api_jobs`.

PRIVACY: recent activity shows display names, project titles and statuses only - never e-mail
addresses, password hashes, proposals or client-private data.

WHAT "RECOMMENDATIONS GENERATED" MEANS
--------------------------------------
The `recommendations` collection holds the LATEST stored top results (at most 100 per project or per
freelancer; stale rows are replaced when a ranking is regenerated). So these are counts of stored
recommendations, not a history of every recommendation ever shown, and no impressions or clicks are
logged. The pages say so wherever it matters.
"""

from datetime import datetime, timezone

from utils.db import get_db

CLIENT_TO_FREELANCER = "client_to_freelancer"
FREELANCER_TO_PROJECT = "freelancer_to_project"
RECOMMENDATION_TYPES = (CLIENT_TO_FREELANCER, FREELANCER_TO_PROJECT)
TYPE_LABELS = {CLIENT_TO_FREELANCER: "Client → Freelancer", FREELANCER_TO_PROJECT: "Freelancer → Project"}

APPLICATION_STATUSES = ("PENDING", "SHORTLISTED", "ACCEPTED", "REJECTED", "WITHDRAWN")
SCORE_BINS = 10                      # 0-10 %, 10-20 % ... 90-100 %
SCORE_LABELS = [f"{i * 10}–{(i + 1) * 10}%" for i in range(SCORE_BINS)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _db(db):
    return db if db is not None else get_db()


def _group_counts(collection, field, match=None):
    """{value: count} for one field, using a $group aggregation."""
    pipeline = ([{"$match": match}] if match else []) + [{"$group": {"_id": f"${field}", "n": {"$sum": 1}}}]
    return {row["_id"]: row["n"] for row in collection.aggregate(pipeline)}


def _month_labels(months, now=None):
    """['2026-01', ..., '2026-11'] - the last `months` calendar months ending with the current one."""
    now = now or datetime.now(timezone.utc)
    year, month = now.year, now.month
    labels = []
    for _ in range(months):
        labels.append(f"{year:04d}-{month:02d}")
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    return list(reversed(labels))


def _month_start(label):
    year, month = (int(part) for part in label.split("-"))
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _monthly_counts(collection, date_field, labels, match=None):
    """
    {month_label: count} for the given months, from one aggregation. Months with no events are 0 -
    that is a real zero (nothing happened), not a placeholder.
    """
    since = _month_start(labels[0])
    query = {date_field: {"$gte": since}}
    if match:
        query.update(match)
    pipeline = [{"$match": query},
                {"$group": {"_id": {"$dateToString": {"format": "%Y-%m", "date": f"${date_field}"}}, "n": {"$sum": 1}}}]
    found = {row["_id"]: row["n"] for row in collection.aggregate(pipeline)}
    return {label: found.get(label, 0) for label in labels}


# ---------------------------------------------------------------------------
# Platform statistics
# ---------------------------------------------------------------------------
def get_platform_stats(db=None):
    """
    Headline counts for the admin dashboard.

    Projects: the data model supports OPEN, IN_PROGRESS and CLOSED. There is no COMPLETED status, so
    "completed projects" is reported as not tracked (None) instead of being guessed from CLOSED
    (a project can be closed without having been completed).
    """
    db = _db(db)
    roles = _group_counts(db.users, "role")
    project_status = _group_counts(db.projects, "status")
    application_status = _group_counts(db.applications, "status")

    total_projects = sum(project_status.values())
    total_applications = sum(application_status.values())
    return {
        "users_total": sum(roles.values()),
        "freelancers": roles.get("FREELANCER", 0),
        "clients": roles.get("CLIENT", 0),
        "admins": roles.get("ADMIN", 0),
        "projects_total": total_projects,
        "projects_by_status": {
            "OPEN": project_status.get("OPEN", 0),
            "IN_PROGRESS": project_status.get("IN_PROGRESS", 0),
            "CLOSED": project_status.get("CLOSED", 0),
        },
        # "Active" = still being worked on or still taking applications.
        "projects_active": project_status.get("OPEN", 0) + project_status.get("IN_PROGRESS", 0),
        "projects_completed": None,
        "completed_supported": False,
        "applications_total": total_applications,
        "applications_by_status": {status: application_status.get(status, 0) for status in APPLICATION_STATUSES},
        "recommendations_stored": {
            kind: db.recommendations.count_documents({"recommendation_type": kind}) for kind in RECOMMENDATION_TYPES
        },
    }


def get_project_distribution(db=None, category_limit=10):
    """Projects by category (top N), budget type and experience level - blanks are grouped as 'Not set'."""
    db = _db(db)

    def grouped(field, limit=None):
        pipeline = [{"$group": {"_id": {"$ifNull": [f"${field}", ""]}, "n": {"$sum": 1}}}, {"$sort": {"n": -1}}]
        if limit:
            pipeline.append({"$limit": limit})
        rows = [(row["_id"] or "Not set", row["n"]) for row in db.projects.aggregate(pipeline)]
        merged = {}
        for name, n in rows:                       # "" and None both become "Not set"
            merged[name] = merged.get(name, 0) + n
        return sorted(merged.items(), key=lambda item: (-item[1], item[0]))

    return {
        "categories": grouped("category", category_limit),
        "budget_types": grouped("budget_type"),
        "experience_levels": grouped("experience_level"),
    }


def get_recent_activity(db=None, limit=10):
    """
    The newest sign-ups, projects and application changes, merged and sorted by time.
    Only display names, titles and statuses are included - no e-mails and no proposal text.
    """
    db = _db(db)
    events = []
    for user in db.users.find({}, {"name": 1, "role": 1, "created_at": 1}).sort("created_at", -1).limit(limit):
        if user.get("created_at"):
            events.append({"when": user["created_at"], "icon": "fa-user-plus", "kind": "Sign-up",
                           "text": f"{user.get('name', 'Someone')} registered as a {str(user.get('role', '')).lower()}"})
    for project in db.projects.find({}, {"title": 1, "created_at": 1}).sort("created_at", -1).limit(limit):
        if project.get("created_at"):
            events.append({"when": project["created_at"], "icon": "fa-briefcase", "kind": "Project",
                           "text": f"Project posted: {project.get('title', 'Untitled')}"})
    for app in db.applications.find({}, {"project_title": 1, "status": 1, "updated_at": 1, "applied_at": 1}) \
            .sort("applied_at", -1).limit(limit):
        when = app.get("updated_at") or app.get("applied_at")
        if when:
            status = str(app.get("status", "")).capitalize()
            events.append({"when": when, "icon": "fa-paper-plane", "kind": "Application",
                           "text": f"Application for “{app.get('project_title') or 'a project'}” is {status.lower()}"})
    events.sort(key=lambda event: event["when"], reverse=True)
    return events[:limit]


def get_monthly_activity(db=None, months=12, now=None):
    """New users, projects, applications and stored recommendations per calendar month."""
    db = _db(db)
    labels = _month_labels(months, now)
    return {
        "labels": labels,
        "users": list(_monthly_counts(db.users, "created_at", labels).values()),
        "projects": list(_monthly_counts(db.projects, "created_at", labels).values()),
        "applications": list(_monthly_counts(db.applications, "applied_at", labels).values()),
        "recommendations": {
            kind: list(_monthly_counts(db.recommendations, "created_at", labels, {"recommendation_type": kind}).values())
            for kind in RECOMMENDATION_TYPES
        },
    }


# ---------------------------------------------------------------------------
# Recommendation analytics
# ---------------------------------------------------------------------------
def get_recommendation_stats(db=None):
    """
    Per direction: how many recommendations are stored, their average / highest / lowest match score and
    a 10-bucket distribution. Scores are the engines' weighted 0-1 match scores - a ranking signal,
    NOT an accuracy figure (see services/evaluation_service.py for accuracy-style metrics).
    """
    db = _db(db)
    out = {}
    for kind in RECOMMENDATION_TYPES:
        base = {"recommendation_type": kind}
        numeric = {**base, "match_score": {"$type": "number"}}
        summary = list(db.recommendations.aggregate([
            {"$match": numeric},
            {"$group": {"_id": None, "n": {"$sum": 1}, "avg": {"$avg": "$match_score"},
                        "max": {"$max": "$match_score"}, "min": {"$min": "$match_score"}}}]))
        row = summary[0] if summary else None

        boundaries = [i / SCORE_BINS for i in range(SCORE_BINS)] + [1.0000001]      # last bin includes a score of exactly 1.0
        buckets = db.recommendations.aggregate([
            {"$match": numeric},
            {"$bucket": {"groupBy": "$match_score", "boundaries": boundaries, "default": "out_of_range",
                         "output": {"n": {"$sum": 1}}}}])
        distribution = [0] * SCORE_BINS
        for bucket in buckets:
            if bucket["_id"] != "out_of_range":
                distribution[min(SCORE_BINS - 1, int(round(bucket["_id"] * SCORE_BINS)))] = bucket["n"]

        out[kind] = {
            "label": TYPE_LABELS[kind],
            "total": db.recommendations.count_documents(base),
            "scored": row["n"] if row else 0,
            "average": round(row["avg"], 4) if row and row.get("avg") is not None else None,
            "highest": round(row["max"], 4) if row and row.get("max") is not None else None,
            "lowest": round(row["min"], 4) if row and row.get("min") is not None else None,
            "distribution": distribution,
            "distribution_labels": SCORE_LABELS,
            "distinct_projects": len(db.recommendations.distinct("project_id", base)),
            "distinct_freelancers": len(db.recommendations.distinct("freelancer_id", base)),
        }
    return out


def _top_skills(collection, array_field, match=None, limit=10):
    """Most frequent values of an array-of-strings field, case-insensitive, via $unwind + $group."""
    pipeline = [{"$match": {**(match or {}), array_field: {"$type": "array"}}},
                {"$unwind": f"${array_field}"},
                {"$match": {array_field: {"$type": "string", "$ne": ""}}},
                {"$group": {"_id": {"$toLower": {"$trim": {"input": f"${array_field}"}}}, "n": {"$sum": 1}}},
                {"$sort": {"n": -1, "_id": 1}},
                {"$limit": limit}]
    return [(row["_id"], row["n"]) for row in collection.aggregate(pipeline)]


def get_skill_stats(db=None, limit=10):
    """Most-wanted skills (project requirements), most-offered skills (freelancer profiles) and most-matched skills."""
    db = _db(db)
    return {
        "required_by_projects": _top_skills(db.projects, "required_skills", limit=limit),
        "offered_by_freelancers": _top_skills(db.freelancers, "skills", limit=limit),
        "matched_in_recommendations": {
            kind: _top_skills(db.recommendations, "matching_skills", {"recommendation_type": kind}, limit)
            for kind in RECOMMENDATION_TYPES
        },
    }


def get_conversion_stats(db=None):
    """
    Application outcomes, plus how often an application was for a (project, freelancer) pair that had
    been recommended BEFORE the freelancer applied.

    Read this carefully (the pages repeat it): the platform does not log which recommendations were
    shown or clicked, so this is not a click-through rate. "Recommended before applying" only says
    the engine had already stored that pair. Freelancer → Project recommendations also skip projects
    the freelancer already applied to and are re-written on each refresh, so that direction is
    undercounted. The numbers are therefore indicative at best, and with few applications they are
    not statistically meaningful.
    """
    db = _db(db)
    by_status = {status: 0 for status in APPLICATION_STATUSES}
    by_status.update({k: v for k, v in _group_counts(db.applications, "status").items() if k in by_status})
    total = sum(by_status.values())

    def rate(n, d):
        return round(n / d, 4) if d else None

    result = {
        "applications_total": total,
        "by_status": by_status,
        "decided": by_status["ACCEPTED"] + by_status["REJECTED"],
        "acceptance_rate": rate(by_status["ACCEPTED"], total),
        "shortlist_or_accept_rate": rate(by_status["SHORTLISTED"] + by_status["ACCEPTED"], total),
        "withdrawal_rate": rate(by_status["WITHDRAWN"], total),
        "recommended_before_applying": None,
    }
    if not total:
        return result

    pipeline = [
        {"$match": {"applied_at": {"$type": "date"}}},
        {"$limit": 20000},
        {"$lookup": {
            "from": "recommendations",
            "let": {"p": "$project_id", "f": "$freelancer_id", "t": "$applied_at"},
            "pipeline": [
                {"$match": {"$expr": {"$and": [{"$eq": ["$project_id", "$$p"]}, {"$eq": ["$freelancer_id", "$$f"]},
                                               {"$lte": ["$created_at", "$$t"]}]}}},
                {"$group": {"_id": "$recommendation_type"}}],
            "as": "types"}},
        {"$project": {"types": "$types._id"}},
    ]
    counts = {CLIENT_TO_FREELANCER: 0, FREELANCER_TO_PROJECT: 0, "either": 0}
    examined = 0
    for row in db.applications.aggregate(pipeline):
        examined += 1
        types = set(row.get("types") or [])
        for kind in RECOMMENDATION_TYPES:
            counts[kind] += kind in types
        counts["either"] += bool(types)
    result["recommended_before_applying"] = {
        "examined": examined,
        CLIENT_TO_FREELANCER: counts[CLIENT_TO_FREELANCER],
        FREELANCER_TO_PROJECT: counts[FREELANCER_TO_PROJECT],
        "either": counts["either"],
        "either_rate": rate(counts["either"], examined),
    }
    return result


# ---------------------------------------------------------------------------
# Everything the analytics page needs, plus the chart payload
# ---------------------------------------------------------------------------
def get_analytics(db=None, months=12):
    db = _db(db)
    return {
        "stats": get_platform_stats(db),
        "projects": get_project_distribution(db),
        "recommendations": get_recommendation_stats(db),
        "skills": get_skill_stats(db),
        "conversion": get_conversion_stats(db),
        "monthly": get_monthly_activity(db, months),
        "recent": get_recent_activity(db),
    }


def _pairs(rows):
    return [name for name, _ in rows], [n for _, n in rows]


def build_chart_payload(analytics):
    """
    Turn get_analytics() output into the JSON the Chart.js code (static/js/analytics.js) draws.
    Each chart is {type, labels, datasets:[{label, data}]}; the JS shows an empty state when every
    value is zero, so no chart is ever drawn from made-up data.
    """
    stats, monthly, recs, skills = analytics["stats"], analytics["monthly"], analytics["recommendations"], analytics["skills"]
    project_labels, project_values = _pairs(analytics["projects"]["categories"])
    required_labels, required_values = _pairs(skills["required_by_projects"])
    merged = {}                                    # both directions together, then the overall top 10
    for rows in skills["matched_in_recommendations"].values():
        for name, n in rows:
            merged[name] = merged.get(name, 0) + n
    matched_labels, matched_values = _pairs(sorted(merged.items(), key=lambda item: (-item[1], item[0]))[:10])
    status_names = {"PENDING": "Pending", "SHORTLISTED": "Shortlisted", "ACCEPTED": "Accepted",
                    "REJECTED": "Rejected", "WITHDRAWN": "Withdrawn"}
    return {
        "users": {"type": "doughnut", "labels": ["Freelancers", "Clients", "Admins"],
                  "datasets": [{"label": "Users", "data": [stats["freelancers"], stats["clients"], stats["admins"]]}]},
        "projectStatus": {"type": "doughnut", "labels": ["Open", "In progress", "Closed"],
                          "datasets": [{"label": "Projects", "data": [stats["projects_by_status"]["OPEN"],
                                                                      stats["projects_by_status"]["IN_PROGRESS"],
                                                                      stats["projects_by_status"]["CLOSED"]]}]},
        "projectCategories": {"type": "bar", "horizontal": True, "labels": project_labels,
                              "datasets": [{"label": "Projects", "data": project_values}]},
        "applicationStatus": {"type": "doughnut", "labels": [status_names[s] for s in APPLICATION_STATUSES],
                              "datasets": [{"label": "Applications",
                                            "data": [stats["applications_by_status"][s] for s in APPLICATION_STATUSES]}]},
        "scoreDistribution": {"type": "bar", "labels": SCORE_LABELS,
                              "datasets": [{"label": TYPE_LABELS[kind], "data": recs[kind]["distribution"]}
                                           for kind in RECOMMENDATION_TYPES]},
        "requiredSkills": {"type": "bar", "horizontal": True, "labels": required_labels,
                           "datasets": [{"label": "Projects requiring the skill", "data": required_values}]},
        "matchedSkills": {"type": "bar", "horizontal": True, "labels": matched_labels,
                          "datasets": [{"label": "Times matched in stored recommendations", "data": matched_values}]},
        "monthlyActivity": {"type": "line", "labels": monthly["labels"],
                            "datasets": [{"label": "New users", "data": monthly["users"]},
                                         {"label": "New projects", "data": monthly["projects"]},
                                         {"label": "Applications", "data": monthly["applications"]}]},
        "recommendationActivity": {"type": "line", "labels": monthly["labels"],
                                   "datasets": [{"label": TYPE_LABELS[kind], "data": monthly["recommendations"][kind]}
                                                for kind in RECOMMENDATION_TYPES]},
    }
