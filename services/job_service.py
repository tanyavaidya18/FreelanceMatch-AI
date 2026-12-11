"""
Real Upwork job search/browse logic for FreelanceMatch (Phase 6).

READ-ONLY with respect to `api_jobs`: nothing in this file inserts,
updates, or deletes documents in that collection. It only ever queries it,
using MongoDB skip()/limit() for pagination so the full 53,058-document
collection is never loaded into Python for a single page request.
"""

import re
from utils.db import get_db


def search_jobs(filters, page=1, per_page=20):
    """
    filters keys (all optional): keyword, country, job_type
    ("hourly" | "fixed"), min_budget, max_budget

    min_budget/max_budget apply to `budget` for fixed-price jobs and to
    `hourly_low`/`hourly_high` for hourly jobs, matched against whichever
    field is populated for a given job.
    """
    db = get_db()
    query = {}

    keyword = (filters.get("keyword") or "").strip()
    if keyword:
        pattern = {"$regex": re.escape(keyword), "$options": "i"}
        query["$or"] = [
            {"title": pattern},
            {"description": pattern},
        ]

    country = (filters.get("country") or "").strip()
    if country:
        query["location"] = {"$regex": re.escape(country), "$options": "i"}

    job_type = (filters.get("job_type") or "").strip().lower()
    if job_type == "hourly":
        query["is_hourly"] = True
    elif job_type == "fixed":
        query["is_hourly"] = False

    min_budget = filters.get("min_budget")
    max_budget = filters.get("max_budget")
    if min_budget not in (None, "") or max_budget not in (None, ""):
        budget_conditions = []

        fixed_range = {}
        hourly_range = {}
        if min_budget not in (None, ""):
            fixed_range["$gte"] = float(min_budget)
            hourly_range["$gte"] = float(min_budget)
        if max_budget not in (None, ""):
            fixed_range["$lte"] = float(max_budget)
            hourly_range["$lte"] = float(max_budget)

        budget_conditions.append({"budget": fixed_range})
        budget_conditions.append({"hourly_low": hourly_range})

        if "$or" in query:
            # Combine the keyword $or with the budget $or using $and,
            # since MongoDB only allows one top-level $or key per query dict.
            query = {"$and": [{"$or": query.pop("$or")}, {"$or": budget_conditions}]}
        else:
            query["$or"] = budget_conditions

    total = db.api_jobs.count_documents(query)
    skip = max(page - 1, 0) * per_page
    cursor = (
        db.api_jobs.find(query)
        .sort("published_date", -1)
        .skip(skip)
        .limit(per_page)
    )
    results = list(cursor)

    return results, total


def get_job_by_id(job_mongo_id):
    """Look up a single api_jobs document by its Mongo _id (as a string)."""
    from bson import ObjectId
    from bson.errors import InvalidId
    db = get_db()
    try:
        oid = ObjectId(job_mongo_id)
    except (InvalidId, TypeError):
        return None
    return db.api_jobs.find_one({"_id": oid})
