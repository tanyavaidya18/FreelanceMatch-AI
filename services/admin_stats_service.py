"""
Admin dashboard statistics (Phase 24C). REAL database data only: every function returns zeros / empty lists when
there is nothing, never sample data. Read-only (reads users, projects, project_contracts, applications,
recommendations, api_jobs, chatbot_history, flagged_jobs, user_reports, audit_logs, user_activity,
evaluation_reports). `api_jobs` is only read, never written.

Currencies: platform budgets are DEFAULT_CURRENCY (INR); dataset (api_jobs) budgets are USD. They are always returned
as separate series and never summed or averaged together.
Dataset aggregations are bounded (sample caps) and cached in memory for RECOMMENDATION_CACHE_TTL seconds.
"""

import csv
import io
import json
import logging
import os
import threading
import time
from datetime import timedelta

from utils.common import aware, clean_str, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)
API_SKILL_SAMPLE = 1500
_cache, _lock = {}, threading.Lock()
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def clear_cache():
    with _lock:
        _cache.clear()


def _cached(key, builder):
    from flask import current_app, has_app_context
    ttl = current_app.config.get("RECOMMENDATION_CACHE_TTL", 600) if has_app_context() else 600
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
    value = builder()
    with _lock:
        _cache[key] = (time.time(), value)
    return value


def _month_labels(months=12, now=None):
    now = now or utcnow()
    y, m, out = now.year, now.month, []
    for _ in range(months):
        out.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return list(reversed(out))


def _group(coll, field, match=None):
    pipe = ([{"$match": match}] if match else []) + [{"$group": {"_id": f"${field}", "n": {"$sum": 1}}}]
    return {r["_id"]: r["n"] for r in coll.aggregate(pipe)}


def _monthly(coll, date_field, labels, match=None, key_field=None):
    """{series_key: {label: n}}; bucketing in Python over a bounded, date-filtered cursor (works on any MongoDB)."""
    since = aware(__import__("datetime").datetime.strptime(labels[0] + "-01", "%Y-%m-%d"))
    q = {date_field: {"$gte": since}}
    q.update(match or {})
    out = {}
    proj = {date_field: 1}
    if key_field:
        proj[key_field] = 1
    for d in coll.find(q, proj).limit(200000):
        when = aware(d.get(date_field))
        if when is None or not hasattr(when, "strftime"):
            continue
        label = when.strftime("%Y-%m")
        if label in labels:
            s = d.get(key_field) if key_field else "all"
            out.setdefault(s, {l: 0 for l in labels})[label] += 1
    return out


# ------------------------------------------------------------------------------------------------ headline
def overview():
    db = get_db()
    roles = _group(db.users, "role")
    status = _group(db.users, "status")
    projects = _group(db.projects, "status")
    contracts = _group(db.project_contracts, "status")
    apps = _group(db.applications, "status")
    return {
        "users_total": sum(roles.values()), "freelancers": roles.get("FREELANCER", 0), "clients": roles.get("CLIENT", 0),
        "admins": roles.get("ADMIN", 0), "suspended": status.get("SUSPENDED", 0), "deleted": status.get("DELETED", 0),
        "projects_total": sum(projects.values()), "projects_by_status": projects,
        "projects_active": sum(projects.get(s, 0) for s in ("OPEN", "IN_PROGRESS", "UNDER_REVIEW")),
        "projects_completed": projects.get("COMPLETED", 0),
        "contracts_total": sum(contracts.values()), "contracts_by_status": contracts,
        "contracts_active": contracts.get("IN_PROGRESS", 0) + contracts.get("UNDER_REVIEW", 0),
        "contracts_completed": contracts.get("COMPLETED", 0),
        "applications_total": sum(apps.values()), "applications_by_status": apps,
        "flags": _flag_counts(), "reports_by_status": _group(db.user_reports, "status"),
    }


def _flag_counts():
    try:
        from services import fraud_service
        return fraud_service.flag_counts()
    except Exception:
        return {"PENDING_REVIEW": 0, "CONFIRMED_SUSPICIOUS": 0, "DISMISSED": 0, "total": 0}


def application_stats():
    db = get_db()
    by = _group(db.applications, "status")
    total = sum(by.values())
    decided = by.get("ACCEPTED", 0) + by.get("REJECTED", 0)
    labels = _month_labels(6)
    monthly = _monthly(db.applications, "applied_at", labels).get("all", {l: 0 for l in labels})
    return {"total": total, "by_status": by, "acceptance_rate": round(by.get("ACCEPTED", 0) / decided, 4) if decided else None,
            "monthly_labels": labels, "monthly": [monthly[l] for l in labels]}


def user_growth(months=12):
    labels = _month_labels(months)
    series = _monthly(get_db().users, "created_at", labels, key_field="role")
    return {"labels": labels, "series": {role: [vals[l] for l in labels] for role, vals in sorted(series.items())},
            "total": [sum(vals[l] for vals in series.values()) for l in labels]}


def completion_stats():
    db = get_db()
    contracts = list(db.project_contracts.find({}, {"status": 1, "created_at": 1, "completed_at": 1, "updated_at": 1}).limit(50000))
    by = {}
    days = []
    for c in contracts:
        by[c.get("status")] = by.get(c.get("status"), 0) + 1
        if c.get("status") == "COMPLETED":
            end, start = aware(c.get("completed_at") or c.get("updated_at")), aware(c.get("created_at"))
            if end and start:
                days.append(max(0.0, (end - start).total_seconds() / 86400))
    total = len(contracts)
    return {"total": total, "by_status": by, "completed": by.get("COMPLETED", 0), "cancelled": by.get("CANCELLED", 0),
            "completion_rate": round(by.get("COMPLETED", 0) / total, 4) if total else None,
            "avg_days_to_complete": round(sum(days) / len(days), 1) if days else None}


def recommendation_stats():
    from services import analytics_service as an
    out = {}
    for kind, row in an.get_recommendation_stats().items():
        out[kind] = {k: row[k] for k in ("label", "total", "scored", "average", "highest", "lowest", "distribution",
                                         "distribution_labels")}
    return out


# ------------------------------------------------------------------------------------------------ skills & budgets
def _platform_skills(limit):
    from collections import Counter
    counter = Counter()
    for d in get_db().projects.find({"required_skills": {"$type": "array"}}, {"required_skills": 1}).limit(100000):
        for skill in {x.strip().lower() for x in d["required_skills"] if isinstance(x, str) and x.strip()}:
            counter[skill] += 1
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def _api_skills(limit):
    def build():
        from collections import Counter
        counter, n = Counter(), 0
        try:
            from ml.preprocessing import clean_text
            from ml.skill_extractor import extract_skills
        except Exception:
            return {"rows": [], "sampled": 0}
        for d in get_db().api_jobs.find({}, {"title": 1, "description": 1, "skills": 1}).limit(API_SKILL_SAMPLE):   # read-only
            n += 1
            skills = d.get("skills") if isinstance(d.get("skills"), list) else None
            if skills is None:
                skills = extract_skills(clean_text(f"{d.get('title') or ''} . {str(d.get('description') or '')[:2000]}"))
            for s in {str(x).strip() for x in skills if isinstance(x, str) and x.strip()}:
                counter[s.lower()] += 1
        return {"rows": sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])), "sampled": n}
    data = _cached(("api_skills",), build)
    return data["rows"][:limit], data["sampled"]


def skills_demand(limit=10):
    api_rows, sampled = _api_skills(limit)
    return {"platform": _platform_skills(limit), "dataset": api_rows, "dataset_sample": sampled,
            "dataset_note": f"Dataset skills are extracted from a sample of at most {API_SKILL_SAMPLE} Upwork postings."}


def budget_trends(months=12):
    from config import Config
    db = get_db()
    labels = _month_labels(months)
    platform = {}
    for d in db.projects.find({"budget": {"$type": "number"}}, {"budget": 1, "budget_type": 1, "currency": 1, "created_at": 1}).limit(100000):
        when = aware(d.get("created_at"))
        if not when or when.strftime("%Y-%m") not in labels:
            continue
        key = (d.get("currency") or Config.DEFAULT_CURRENCY, (d.get("budget_type") or "FIXED").upper())
        platform.setdefault(key, {}).setdefault(when.strftime("%Y-%m"), []).append(d["budget"])
    plat_series = [{"currency": c, "type": t, "label": f"{t.title()} ({c})",
                    "values": [round(sum(m[l]) / len(m[l]), 2) if l in m else None for l in labels],
                    "count": sum(len(v) for v in m.values())} for (c, t), m in sorted(platform.items())]

    def api_build():
        out = {}
        for is_hourly, field in ((False, "budget"), (True, "hourly_low")):
            rows = db.api_jobs.aggregate([
                {"$match": {"is_hourly": is_hourly, field: {"$type": "number"}}},
                {"$group": {"_id": None, "n": {"$sum": 1}, "avg": {"$avg": f"${field}"}}}])
            row = next(iter(rows), None)
            has = bool(row and row.get("avg") is not None)
            out["hourly" if is_hourly else "fixed"] = {"count": row["n"] if has else 0,
                                                      "average": round(row["avg"], 2) if has else None}
        return out
    return {"labels": labels, "platform": plat_series, "platform_currency": Config.DEFAULT_CURRENCY,
            "dataset": _cached(("api_budget",), api_build), "dataset_currency": "USD",
            "note": "Platform budgets (INR) and dataset budgets (USD) are shown separately and never mixed."}


# ------------------------------------------------------------------------------------------------ chatbot
def chatbot_stats(days=30):
    db = get_db()
    since = utcnow() - timedelta(days=days)
    rows = list(db.chatbot_history.find({"role": "assistant", "created_at": {"$gte": since}},
                                        {"intent": 1, "provider": 1, "used_fallback": 1, "created_at": 1}).limit(100000))
    by_day, intents, providers, fb = {}, {}, {}, 0
    for r in rows:
        day = aware(r["created_at"]).strftime("%Y-%m-%d")
        by_day[day] = by_day.get(day, 0) + 1
        intents[r.get("intent") or "unknown"] = intents.get(r.get("intent") or "unknown", 0) + 1
        providers[r.get("provider") or "none"] = providers.get(r.get("provider") or "none", 0) + 1
        fb += 1 if r.get("used_fallback") else 0
    total = len(rows)
    return {"days": days, "total_answers": total, "by_day": sorted(by_day.items()),
            "intents": sorted(intents.items(), key=lambda kv: -kv[1]), "providers": sorted(providers.items(), key=lambda kv: -kv[1]),
            "fallback_rate": round(fb / total, 4) if total else None, "fallbacks": fb,
            "users": len({str(x) for x in db.chatbot_history.distinct("user_id", {"created_at": {"$gte": since}})})}


# ------------------------------------------------------------------------------------------------ evaluation
def evaluation_summary():
    db = get_db()
    out = {}
    for kind in ("tfidf", "semantic", "budget"):
        q = {"kind": kind} if kind != "tfidf" else {"$or": [{"kind": "tfidf"}, {"kind": {"$exists": False}}]}
        doc = db.evaluation_reports.find_one(q, sort=[("generated_at", -1)])
        out[kind] = {"db": _eval_row(kind, doc) if doc else None, "file": _eval_row(kind, _read_report_file(kind))}
    return out


def _read_report_file(kind):
    name = {"tfidf": "tfidf_offline_evaluation.json", "semantic": "semantic_evaluation.json", "budget": "budget_model_evaluation.json"}[kind]
    try:
        with open(os.path.join(REPORTS_DIR, name), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _eval_row(kind, doc):
    if not doc:
        return None
    gen = doc.get("generated_at")
    row = {"generated_at": gen.strftime("%Y-%m-%d %H:%M UTC") if hasattr(gen, "strftime") else str(gen or "unknown"), "metrics": []}
    try:
        if kind == "tfidf":
            for label, r in ((doc.get("evaluation_results") or {}).get("labels") or {}).items():
                at10 = (r.get("at_k") or {}).get("10") or {}
                row["metrics"].append({"name": f"{label}: precision@10", "value": at10.get("precision"), "baseline": at10.get("random_precision")})
                row["metrics"].append({"name": f"{label}: MRR", "value": r.get("mrr"), "baseline": r.get("random_mrr")})
        elif kind == "budget":
            for k, r in (doc.get("kinds") or {}).items():
                sel = r.get("selected_model")
                test = ((r.get("models") or {}).get(sel) or {}).get("test_fit_on_train_only") or {}
                row["metrics"].append({"name": f"{k} ({r.get('unit')}): MAE, {sel}", "value": test.get("mae_usd"),
                                       "baseline": ((r.get("baseline_median") or {}).get("test") or {}).get("mae_usd")})
        else:
            row["metrics"].append({"name": "proxy evaluation (no human labels)", "value": None, "baseline": None})
            row["note"] = doc.get("hybrid_note")
    except Exception:
        logger.exception("could not summarise %s report", kind)
    return row


# ------------------------------------------------------------------------------------------------ activity logs
def activity_logs(source="audit", action="", actor="", page=1, per_page=25):
    """Filtered, paginated audit_logs or user_activity. `action`/`actor` pass through clean_str / to_oid only."""
    db = get_db()
    coll = db.user_activity if source == "activity" else db.audit_logs
    q = {}
    action = clean_str(action, 60)
    if action:
        q["action"] = action
    field = "user_id" if source == "activity" else "actor_id"
    actor = clean_str(actor, 24)
    if actor:
        oid = to_oid(actor)
        q[field] = oid if oid else "__none__"
    page, per_page = max(int(page or 1), 1), max(1, min(int(per_page or 25), 100))
    total = coll.count_documents(q)
    rows = list(coll.find(q).sort("created_at", -1).skip((page - 1) * per_page).limit(per_page))
    names = {u["_id"]: u.get("name") for u in db.users.find({"_id": {"$in": [r.get(field) for r in rows if r.get(field)]}}, {"name": 1})}
    for r in rows:
        r["actor_name"] = names.get(r.get(field)) or ("system / anonymous" if not r.get(field) else "unknown")
    return rows, total


# ------------------------------------------------------------------------------------------------ CSV
def csv_safe(value):
    """Neutralise spreadsheet formulas: a text cell starting with = + - @ (or tab/CR) gets a leading quote."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def to_csv(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([csv_safe(h) for h in header])
    for r in rows:
        w.writerow([csv_safe(c) for c in r])
    return buf.getvalue()


def export_rows(kind):
    db = get_db()
    if kind == "users-growth":
        g = user_growth(24)
        roles = list(g["series"])
        return ["month"] + roles + ["total"], [[l] + [g["series"][r][i] for r in roles] + [g["total"][i]] for i, l in enumerate(g["labels"])]
    if kind == "skills-demand":
        d = skills_demand(50)
        return ["source", "skill", "count"], [["platform", s, n] for s, n in d["platform"]] + [["dataset_sample", s, n] for s, n in d["dataset"]]
    if kind == "applications":
        rows = [[s, n] for s, n in sorted(_group(db.applications, "status").items(), key=lambda kv: str(kv[0]))]
        return ["status", "count"], rows
    if kind == "flagged":
        from services import fraud_service
        items, _ = fraud_service.list_flags(per_page=100)
        return (["id", "source", "title", "risk_score", "status", "created_at"],
                [[str(f["_id"]), f.get("source"), f.get("title"), f.get("risk_score"), f.get("status"), f.get("created_at")] for f in items])
    if kind == "audit":
        rows = db.audit_logs.find({}).sort("created_at", -1).limit(10000)
        return (["time", "action", "actor_id", "actor_role", "target_type", "target_id", "ip"],
                [[r.get("created_at"), r.get("action"), r.get("actor_id"), r.get("actor_role"), r.get("target_type"),
                  r.get("target_id"), r.get("ip")] for r in rows])
    return None


def chart_payload():
    """All chart data for the insights page, JSON-safe."""
    ov, g, apps = overview(), user_growth(), application_stats()
    chat, bt, sk = chatbot_stats(), budget_trends(), skills_demand()
    rec = recommendation_stats()
    return {
        "growth": {"labels": g["labels"], "series": g["series"]},
        "applications": {"labels": list(apps["by_status"]), "data": list(apps["by_status"].values())},
        "projects": {"labels": [str(k) for k in ov["projects_by_status"]], "data": list(ov["projects_by_status"].values())},
        "platformSkills": {"labels": [s for s, _ in sk["platform"]], "data": [n for _, n in sk["platform"]]},
        "datasetSkills": {"labels": [s for s, _ in sk["dataset"]], "data": [n for _, n in sk["dataset"]]},
        "budgetPlatform": {"labels": bt["labels"], "series": [{"label": s["label"], "data": s["values"]} for s in bt["platform"]]},
        "chatDay": {"labels": [d for d, _ in chat["by_day"]], "data": [n for _, n in chat["by_day"]]},
        "chatIntent": {"labels": [i for i, _ in chat["intents"]], "data": [n for _, n in chat["intents"]]},
        "recs": {"labels": list(rec.values())[0]["distribution_labels"] if rec else [],
                 "series": [{"label": r["label"], "data": r["distribution"]} for r in rec.values()]},
    }
