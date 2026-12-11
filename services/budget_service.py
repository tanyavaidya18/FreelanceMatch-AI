"""
Budget estimation service (Phase 23A). Wraps ml/budget_model.py.

estimate() returns an indicative range learned from Upwork-style postings (USD / USD per hour). It is a market
reference with a wide, honestly reported uncertainty - never a quote. When the trained artifacts are missing it
falls back to a median-by-category statistic and says so ("baseline statistic").
"""

import logging
import re
from datetime import datetime, timezone

from config import Config
from utils.currency import rate_note, to_default_currency
from utils.db import get_db

logger = logging.getLogger(__name__)

REPORT_COLLECTION = "evaluation_reports"
REPORT_KIND = "budget"
# Used only when no trained artifact AND no meta are available (rough, clearly labelled).
LAST_RESORT = {"fixed": {"low": 50.0, "mid": 150.0, "high": 600.0}, "hourly": {"low": 10.0, "mid": 22.0, "high": 45.0}}
BASE_LIMITATIONS = [
    "Learned from Upwork postings (USD); platform budgets in other currencies are converted at an approximate configured rate.",
    "The estimate uses text, skills, category and country only - not scope details, deadlines or freelancer seniority.",
    "Posted budgets are what clients wrote, not what work finally cost.",
]


def _kind(project_type):
    return "hourly" if str(project_type or "").strip().upper() in ("HOURLY", "HOUR", "H") else "fixed"


def _money(amount, currency):
    return None if amount is None else round(float(amount), 2)


def _converted(low, mid, high, unit):
    target = Config.DEFAULT_CURRENCY.upper()
    return {"currency": target, "unit": f"{target}/hour" if "hour" in unit else target,
            "low": round(to_default_currency(low, "USD"), 2), "mid": round(to_default_currency(mid, "USD"), 2),
            "high": round(to_default_currency(high, "USD"), 2), "rate_note": rate_note() if target != "USD" else ""}


def _category_median(meta, category):
    if not meta:
        return None
    return (meta.get("category_medians") or {}).get(category) or meta.get("overall_median")


def _baseline(kind, category, meta):
    median = _category_median(meta, category)
    if median is None:
        lr = LAST_RESORT[kind]
        return lr["low"], lr["mid"], lr["high"], "built-in rough default"
    q = (meta or {}).get("interval") or {"log_q10": -1.0, "log_q90": 1.2}
    import math
    return median * math.exp(q["log_q10"]), float(median), median * math.exp(q["log_q90"]), "category median"


def estimate(title, description, skills=None, project_type="FIXED", category="", country="", currency=None):
    from ml import budget_model as bm
    kind = _kind(project_type)
    unit = bm.UNITS[kind]
    skills = [s for s in (skills or []) if isinstance(s, str)][:40]
    category = (category or "").strip()[:80]
    country = (country or "").strip()[:80]
    title = (title or "")[:300]
    description = (description or "")[:8000]
    pipeline, meta = bm.load_kind(kind)
    limitations = list(BASE_LIMITATIONS)
    available = pipeline is not None and meta is not None
    if available:
        try:
            low, mid, high = bm.predict(pipeline, meta, title, description, skills, category, country)
            test = meta.get("final_test", {})
            r2 = test.get("r2_log")
            cov = meta.get("interval", {}).get("empirical_coverage_on_test")
            note = (f"Model: {meta.get('selected_model')}. On held-out data its typical error was about "
                    f"{test.get('mae_usd')} {unit} (MAE) and R2 on the log scale was {r2}. The range is the 10th-90th percentile of past errors"
                    f"{f' (covered {cov:.0%} of test cases)' if cov else ''}; the true budget can fall outside it.")
            if (test.get("r2_usd") or 0) < 0.4 or (r2 or 0) < 0.4:
                limitations.insert(0, f"Predictive power is low (test R2 {test.get('r2_usd')} in {unit}, {r2} on the log scale): treat this as a rough market reference only.")
            model_name = meta.get("selected_model")
        except Exception:
            logger.exception("budget prediction failed; using baseline")
            available = False
    if not available:
        low, mid, high, basis = _baseline(kind, category, meta)
        model_name = "baseline statistic"
        note = f"No trained model is available, so this is a baseline statistic ({basis}); it ignores the description."
        limitations.insert(0, "Trained budget model not available: showing a baseline statistic, not a prediction.")
    low, mid, high = (_money(x, "USD") for x in (low, mid, high))
    return {"low": low, "mid": mid, "high": high, "unit": unit, "display_currency": "USD",
            "converted": _converted(low, mid, high, unit), "model": model_name, "confidence_note": note,
            "limitations": limitations, "available": bool(available), "kind": kind}


# --- evaluation report persistence ---------------------------------------
def save_budget_report(report, db=None):
    db = db if db is not None else get_db()
    doc = dict(report, kind=REPORT_KIND, generated_at=report.get("generated_at") or datetime.now(timezone.utc))
    return str(db[REPORT_COLLECTION].insert_one(doc).inserted_id)


def latest_budget_report(db=None):
    db = db if db is not None else get_db()
    return db[REPORT_COLLECTION].find_one({"kind": REPORT_KIND}, sort=[("generated_at", -1)])
