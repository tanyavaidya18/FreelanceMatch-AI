"""
Fake / risky job screening (Phase 23B) - TRANSPARENT RULE-BASED scoring.

There is NO labelled fraud data in this project, so NO classifier is trained and none is claimed. Each rule below is
a plain, inspectable heuristic with a fixed weight. The risk score is the sum of triggered weights, capped at 100.
A high score means "a person should look at this", never "this is a scam". Nothing here alters, closes or deletes
a project or bans a user: flagged items go to the `flagged_jobs` queue for an ADMIN decision.

Levels: low < MEDIUM_THRESHOLD <= medium < HIGH_THRESHOLD <= high.  FLAG_THRESHOLD (default = MEDIUM_THRESHOLD) is the
score at which screen_project() queues an item for review.
"""

import hashlib
import logging
import re
from datetime import datetime, timezone

from utils.common import clean_str, to_oid
from utils.db import get_db

logger = logging.getLogger(__name__)

METHOD = "rule-based"
MEDIUM_THRESHOLD = 30
HIGH_THRESHOLD = 60
FLAG_THRESHOLD = 30
MAX_SCORE = 100
DECISIONS = ("CONFIRMED_SUSPICIOUS", "DISMISSED")
MAX_TEXT = 20000

# ---------------------------------------------------------------------------
# Rules: code -> (label, weight)
# ---------------------------------------------------------------------------
RULES = {
    "unrealistic_pay": ("Unrealistic pay promise", 25),
    "suspicious_link": ("Suspicious link", 20),
    "offplatform_contact": ("Moves the conversation off-platform", 20),
    "advance_payment": ("Asks the freelancer to pay first", 35),
    "odd_payment_method": ("Gift cards, crypto or wire transfer", 25),
    "sensitive_info": ("Requests sensitive personal information", 35),
    "spam_text": ("Repeated or spam-like text", 15),
    "shouting": ("Excessive capitals or exclamation marks", 10),
    "duplicate_text": ("Duplicate of another posting", 15),
    "misleading_requirements": ("Contradictory or impossible requirements", 15),
    "vague_with_contact": ("Vague posting with off-platform contact", 15),
}

_UNREALISTIC = [
    re.compile(r"\$\s?\d[\d,]{2,}\s*(?:/|per|a)\s*(?:day|hour|hr)\b", re.I),
    re.compile(r"\b(?:earn|make)\s+(?:up\s+to\s+)?\$?\s?\d[\d,]{3,}\s*(?:/|per|a|each)?\s*(?:day|week|daily|weekly|hour)?", re.I),
    re.compile(r"\b(?:easy|quick|fast)\s+money\b|\bget\s+rich\b|\bguaranteed\s+(?:income|earnings?|profit|returns?)\b|\bno\s+experience\s+(?:needed|required)\b.{0,60}\b(?:earn|\$)", re.I),
    re.compile(r"\bpassive\s+income\b|\bwork\s+(?:only\s+)?\d\s*(?:minutes|mins|hours?)\s+(?:a|per)\s+day\b.{0,60}\b(?:earn|\$)", re.I),
]
_SHORTENERS = re.compile(r"\b(?:bit\.ly|tinyurl\.com|goo\.gl|t\.co|ow\.ly|is\.gd|cutt\.ly|rb\.gy|shorturl\.at|tiny\.cc|rebrand\.ly)/", re.I)
_HTTP_ONLY = re.compile(r"\bhttp://", re.I)
_OFFPLATFORM = re.compile(r"\b(?:telegram|t\.me/|whatsapp|wa\.me/|discord|signal\s+app|skype\s*[:id]|wechat|kik)\b", re.I)
_ADVANCE = re.compile(
    r"\b(?:registration|joining|training|security|processing|application|activation|verification|starter\s*kit)\s+(?:fee|deposit|payment|charge)\b"
    r"|\b(?:pay|send|deposit|transfer)\b[^.]{0,40}\b(?:fee|deposit|upfront|in\s+advance|first)\b"
    r"|\b(?:refundable|small)\s+(?:deposit|fee)\b|\bpurchase\s+(?:your\s+own\s+)?(?:equipment|laptop|software)\s+(?:from|through)\s+(?:us|our)\b"
    r"|\bbuy\s+(?:a\s+)?(?:starter|kit|license)\b", re.I)
_ODD_PAY = re.compile(r"\bgift\s*cards?\b|\bitunes\s+cards?\b|\bamazon\s+cards?\b|\bbitcoin\b|\bcrypto(?:currency)?\b|\busdt\b|\bwire\s+transfer\b|\bwestern\s+union\b|\bmoneygram\b|\bzelle\b|\bcheque\s+will\s+be\s+sent\b|\bcashier'?s?\s+check\b", re.I)
_SENSITIVE = re.compile(
    r"\bssn\b|\bsocial\s+security\b|\bbank\s+(?:account|details|login|password|statement)\b|\b(?:credit|debit)\s+card\b|\bcard\s+(?:number|details|cvv)\b|\bcvv\b"
    r"|\bpassport\b|\baadhaar\b|\bpan\s+card\b|\b(?:otp|one[\s-]time\s+(?:password|code))\b|\bpassword\b|\bdriver'?s?\s+licen[cs]e\b|\bid\s+(?:card|proof)\s+(?:copy|scan|photo)\b|\broutin?g\s+number\b|\bpin\s+number\b", re.I)
_SEND_VERBS = re.compile(r"\b(?:send|share|provide|give|submit|upload|enter|text|email|tell)\b", re.I)
_VAGUE_TITLE = re.compile(r"^\s*(?:(?:urgent|hiring|need|wanted|job|work|data\s+entry|online\s+job|part[\s-]?time|simple\s+task|easy\s+task|no\s+experience)[\s,!\-:]*){1,6}$", re.I)
_URGENT = re.compile(r"\b(?:within|in)\s+(?:1|one|2|two)\s+(?:hours?|hrs?|minutes?|mins?)\b|\bimmediate(?:ly)?\s+(?:start|payment)\b", re.I)
_BIG_SCOPE = re.compile(r"\b(?:full|complete|entire)\s+(?:e-?commerce|platform|website|app|application|social\s+network|erp)\b.{0,80}\b(?:today|tonight|(?:1|one|2|two)\s+(?:hours?|days?))\b", re.I)
_NO_EXP = re.compile(r"\bno\s+experience\b|\bbeginners?\s+welcome\b", re.I)
_EXPERT = re.compile(r"\b(?:\d{1,2}\+?\s+years?\b.{0,30}\bexperience|expert|senior|advanced\s+degree)\b", re.I)
_REMOTE = re.compile(r"\bremote\b|\bwork\s+from\s+home\b", re.I)
_ONSITE = re.compile(r"\b(?:must|need\s+to|required\s+to)\s+(?:be\s+)?(?:on-?site|in[\s-]office|relocate)\b", re.I)
_WORD = re.compile(r"[a-z0-9']+")


def normalize_text(text):
    return re.sub(r"\s+", " ", (text or "")[:MAX_TEXT]).strip()


def text_hash(title, description):
    base = re.sub(r"[^a-z0-9]+", " ", f"{title or ''} {description or ''}".lower()).strip()
    return hashlib.sha256(base.encode("utf-8")).hexdigest()


def _reason(code, detail, weight=None):
    label, w = RULES[code]
    return {"code": code, "label": label, "detail": detail, "weight": int(w if weight is None else weight)}


def _snippet(match, text, radius=25):
    s = max(match.start() - radius, 0)
    return text[s:match.end() + radius].replace("\n", " ").strip()[:90]


def _level(score):
    return "high" if score >= HIGH_THRESHOLD else "medium" if score >= MEDIUM_THRESHOLD else "low"


def _prior_duplicate(digest, exclude_ref=None):
    """True when the same normalized text already exists as another project or flagged item (bounded exact-hash lookup)."""
    try:
        db = get_db()
        q = {"text_hash": digest}
        if exclude_ref:
            q["ref_id"] = {"$ne": str(exclude_ref)}
        return db.flagged_jobs.find_one(q, {"_id": 1}) is not None
    except Exception:
        return False


def _assess_full(title, description, budget=None, budget_type=None, extra=None):
    """Score one posting. Pure apart from an optional duplicate lookup. Returns the contract dict (see module docstring)."""
    extra = extra or {}
    title = normalize_text(title)
    desc = normalize_text(description)
    full = f"{title}\n{desc}"
    reasons = []

    for rx in _UNREALISTIC:
        m = rx.search(full)
        if m:
            reasons.append(_reason("unrealistic_pay", f"Promises very high or effortless earnings: \"{_snippet(m, full)}\"."))
            break
    try:
        b = float(budget) if budget not in (None, "") else None
    except (TypeError, ValueError):
        b = None
    if b is not None and str(budget_type or "").upper() == "HOURLY" and b >= 500 and not any(r["code"] == "unrealistic_pay" for r in reasons):
        reasons.append(_reason("unrealistic_pay", f"Hourly rate of {b:g} is far above any typical rate."))

    m = _SHORTENERS.search(full)
    if m:
        reasons.append(_reason("suspicious_link", f"Uses a link shortener that hides the destination: \"{_snippet(m, full)}\"."))
    elif _HTTP_ONLY.search(full):
        reasons.append(_reason("suspicious_link", "Contains a non-HTTPS (http://) link.", 10))

    offplatform = _OFFPLATFORM.search(full)
    if offplatform:
        reasons.append(_reason("offplatform_contact", f"Asks to continue on {offplatform.group(0).strip()}, outside FreelanceMatch."))

    m = _ADVANCE.search(full)
    if m:
        reasons.append(_reason("advance_payment", f"Appears to ask the freelancer for money first: \"{_snippet(m, full)}\"."))
    m = _ODD_PAY.search(full)
    if m:
        reasons.append(_reason("odd_payment_method", f"Mentions an untraceable or unusual payment method: \"{_snippet(m, full)}\"."))

    m = _SENSITIVE.search(full)
    if m and (_SEND_VERBS.search(full) or re.search(r"\b(?:required|needed|need)\b", full, re.I)):
        reasons.append(_reason("sensitive_info", f"Asks for sensitive information ({m.group(0).lower()}) that a job post should never need."))

    # --- spam-like text ---
    words = _WORD.findall(full.lower())
    spam_notes = []
    if len(words) >= 12:
        top = max((words.count(w) for w in set(words) if len(w) > 3), default=0)
        if top / len(words) > 0.18:
            spam_notes.append("one word makes up over 18% of the text")
        if re.search(r"(\b\w+(?:\s+\w+){0,3}\b)(?:\s+\1){2,}", full.lower()):
            spam_notes.append("a phrase is repeated several times in a row")
        if len(set(words)) / len(words) < 0.35:
            spam_notes.append("very low vocabulary variety")
    if re.search(r"(.)\1{5,}", full):
        spam_notes.append("a character is repeated many times")
    if spam_notes:
        reasons.append(_reason("spam_text", "Text looks repetitive: " + "; ".join(spam_notes) + "."))
    letters = [c for c in full if c.isalpha()]
    caps = (sum(1 for c in letters if c.isupper()) / len(letters)) if len(letters) >= 25 else 0
    shout = []
    if caps > 0.5:
        shout.append(f"{caps:.0%} of letters are capitals")
    if re.search(r"!{3,}", full) or full.count("!") >= 6:
        shout.append("many exclamation marks")
    if shout:
        reasons.append(_reason("shouting", "Pressure-style formatting: " + "; ".join(shout) + "."))

    digest = text_hash(title, desc)
    if len(words) >= 8 and _prior_duplicate(digest, extra.get("ref_id")):
        reasons.append(_reason("duplicate_text", "The same text was already seen in another flagged posting."))

    # --- misleading requirements ---
    mis = []
    if _NO_EXP.search(full) and _EXPERT.search(full):
        mis.append("says no experience is needed but also asks for years of experience or expert skills")
    if _REMOTE.search(full) and _ONSITE.search(full):
        mis.append("claims to be remote but requires being on-site")
    if _URGENT.search(full):
        mis.append("demands work or payment actions within an hour or two")
    if _BIG_SCOPE.search(full):
        mis.append("asks for a very large build in an impossibly short time")
    if mis:
        reasons.append(_reason("misleading_requirements", "Requirements look inconsistent: " + "; ".join(mis) + "."))
    if offplatform and (_VAGUE_TITLE.match(title) or len(words) < 25):
        reasons.append(_reason("vague_with_contact", "Very little description or a vague title, combined with a request to move off-platform."))

    score = min(sum(r["weight"] for r in reasons), MAX_SCORE)
    level = _level(score)
    return {"risk_score": int(score), "level": level, "reasons": reasons, "method": METHOD, "flagged": score >= FLAG_THRESHOLD,
            "text_hash": digest}


def assess(title, description, budget=None, budget_type=None, extra=None):
    """Public API: {risk_score, level, reasons, method, flagged}."""
    return _public(_assess_full(title, description, budget, budget_type, extra))


# ---------------------------------------------------------------------------
# Review queue (flagged_jobs). Read-only with respect to projects / api_jobs.
# ---------------------------------------------------------------------------
def _now():
    return datetime.now(timezone.utc)


def _public(result):
    return {k: v for k, v in result.items() if k != "text_hash"}


def _upsert_flag(source, ref_id, project_id, title, result):
    db = get_db()
    now = _now()
    existing = db.flagged_jobs.find_one({"source": source, "ref_id": str(ref_id)})
    fields = {"title": (title or "")[:200], "risk_score": result["risk_score"], "level": result["level"],
              "reasons": result["reasons"], "method": METHOD, "text_hash": result["text_hash"], "updated_at": now}
    if project_id is not None:
        fields["project_id"] = project_id
    if existing is None:
        doc = dict(fields, source=source, ref_id=str(ref_id), status="PENDING_REVIEW", created_at=now)
        db.flagged_jobs.insert_one(doc)
        return "created"
    # Keep an admin's decision unless the text changed materially (different hash).
    if existing.get("status") != "PENDING_REVIEW" and existing.get("text_hash") == result["text_hash"]:
        return "kept"
    if existing.get("text_hash") != result["text_hash"] and existing.get("status") != "PENDING_REVIEW":
        fields["status"] = "PENDING_REVIEW"
        fields["previous_decision"] = existing.get("status")
    db.flagged_jobs.update_one({"_id": existing["_id"]}, {"$set": fields})
    return "updated"


def _project_doc(project):
    if isinstance(project, dict):
        return project
    oid = to_oid(project)
    return get_db().projects.find_one({"_id": oid}) if oid else None


def assess_project(project):
    p = _project_doc(project)
    if not p:
        return None
    return _assess_full(p.get("title"), p.get("description"), p.get("budget"), p.get("budget_type"), {"ref_id": str(p.get("_id", ""))})


def screen_project(project):
    """Assess a project and queue it when score >= FLAG_THRESHOLD. Never changes the project. Returns the assessment or None."""
    try:
        p = _project_doc(project)
        if not p or p.get("_id") is None:
            return None
        result = assess_project(p)
        if result["flagged"]:
            _upsert_flag("project", p["_id"], p["_id"], p.get("title"), result)
        else:
            # Score dropped after an edit: withdraw a still-pending flag (admin decisions are never touched).
            get_db().flagged_jobs.delete_one({"source": "project", "ref_id": str(p["_id"]), "status": "PENDING_REVIEW"})
        return _public(result)
    except Exception:
        logger.exception("fraud screening failed")
        return None


def scan_projects(limit=500):
    limit = max(1, min(int(limit or 500), 2000))
    scanned = flagged = 0
    for p in get_db().projects.find({}).sort("created_at", -1).limit(limit):
        scanned += 1
        r = screen_project(p)
        flagged += bool(r and r["flagged"])
    return {"scanned": scanned, "flagged": flagged}


def scan_api_jobs(limit=2000, skip=0):
    """Bounded read-only scan of the imported dataset sample. Only writes to flagged_jobs."""
    limit = max(1, min(int(limit or 2000), 5000))
    skip = max(int(skip or 0), 0)
    scanned = flagged = 0
    cur = get_db().api_jobs.find({}, {"title": 1, "description": 1, "budget": 1, "is_hourly": 1}).skip(skip).limit(limit)
    for j in cur:
        scanned += 1
        desc = j.get("description") or j.get("body") or ""
        r = _assess_full(j.get("title"), desc, j.get("budget"), "HOURLY" if j.get("is_hourly") else "FIXED", {"ref_id": str(j["_id"])})
        if r["flagged"]:
            flagged += 1
            _upsert_flag("api_job", j["_id"], None, j.get("title"), r)
    return {"scanned": scanned, "flagged": flagged, "next_skip": skip + scanned}


# ---------------------------------------------------------------------------
# Queue API for admins
# ---------------------------------------------------------------------------
def list_flags(status=None, source=None, page=1, per_page=20):
    q = {}
    if status in ("PENDING_REVIEW", "CONFIRMED_SUSPICIOUS", "DISMISSED"):
        q["status"] = status
    if source in ("project", "api_job"):
        q["source"] = source
    page, per_page = max(int(page or 1), 1), max(1, min(int(per_page or 20), 100))
    coll = get_db().flagged_jobs
    total = coll.count_documents(q)
    items = list(coll.find(q).sort([("risk_score", -1), ("created_at", -1)]).skip((page - 1) * per_page).limit(per_page))
    return items, total


def get_flag(flag_id):
    oid = to_oid(flag_id)
    return get_db().flagged_jobs.find_one({"_id": oid}) if oid else None


def review_flag(flag_id, admin_id, decision, note=""):
    """Record an admin decision. Does NOT ban anyone, close or remove the project. Returns True when updated."""
    if decision not in DECISIONS:
        return False
    oid = to_oid(flag_id)
    if oid is None:
        return False
    now = _now()
    res = get_db().flagged_jobs.update_one({"_id": oid}, {"$set": {
        "status": decision, "reviewed_by": to_oid(admin_id) or admin_id, "reviewed_at": now,
        "review_note": clean_str(note, 500) or "", "updated_at": now}})
    if res.matched_count:
        from utils.audit import audit
        audit("fraud.review", actor_id=admin_id, target_type="flagged_job", target_id=flag_id, meta={"decision": decision})
    return bool(res.matched_count)


def flag_counts():
    coll = get_db().flagged_jobs
    out = {"PENDING_REVIEW": 0, "CONFIRMED_SUSPICIOUS": 0, "DISMISSED": 0}
    for s in out:
        out[s] = coll.count_documents({"status": s})
    out["total"] = sum(out.values())
    return out
