"""
Small shared helpers used by every Phase 15-24 module.

  * to_oid()        string -> ObjectId or None (never raises)
  * utcnow()        timezone-aware "now" (all timestamps in MongoDB are UTC)
  * clean_str()     the ONLY way request data should enter a MongoDB filter. Refuses dicts/lists, so a
                    form/JSON value such as {"$ne": ""} can never become a query operator (NoSQL injection).
  * clean_text()    trimmed, control-character-free, length-limited free text
  * oid_str()/serialize()  turn BSON documents into JSON-safe dicts
  * json_error()    uniform JSON error response for the AJAX endpoints
"""

import math
import re
from datetime import date, datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def utcnow():
    return datetime.now(timezone.utc)


def to_oid(value):
    if isinstance(value, ObjectId):
        return value
    if not isinstance(value, str) or len(value) != 24:
        return None
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


def clean_str(value, max_length=200):
    """A plain string or ''. Anything else (dict, list, number, None) becomes ''."""
    if not isinstance(value, str):
        return ""
    return _CONTROL_CHARS.sub("", value).strip()[:max_length]


def clean_text(value, max_length=5000):
    """Free text: keeps newlines and tabs, removes other control characters, trims, limits length."""
    if not isinstance(value, str):
        return ""
    return _CONTROL_CHARS.sub("", value).replace("\r\n", "\n").strip()[:max_length]


def clean_float(value, minimum=None, maximum=None, default=None):
    """Finite float within [minimum, maximum] or `default`."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    if minimum is not None and number < minimum:
        return default
    if maximum is not None and number > maximum:
        return default
    return number


def clean_int(value, minimum=None, maximum=None, default=None):
    number = clean_float(value, minimum, maximum, None)
    return default if number is None else int(number)


def split_list(value, max_items=40, max_length=60):
    """'a, b ,c' (or a list) -> ['a', 'b', 'c'] with duplicates (case-insensitive) removed."""
    if isinstance(value, str):
        parts = re.split(r"[,\n;]", value)
    elif isinstance(value, (list, tuple)):
        parts = [p for p in value if isinstance(p, str)]
    else:
        parts = []
    seen, out = set(), []
    for part in parts:
        item = clean_str(part, max_length)
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
        if len(out) >= max_items:
            break
    return out


def serialize(value):
    """Recursively convert ObjectId/datetime so a document can go through jsonify()."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serialize(v) for v in value]
    return value


def json_error(message, status=400, **extra):
    from flask import jsonify
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return jsonify(payload), status


def aware(dt):
    """Mongo returns naive datetimes (UTC); make them aware so they can be compared with utcnow()."""
    if isinstance(dt, datetime) and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def money(amount, currency="INR"):
    if amount is None:
        return "Not specified"
    symbol = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(currency, currency + " ")
    return f"{symbol}{amount:,.0f}"
