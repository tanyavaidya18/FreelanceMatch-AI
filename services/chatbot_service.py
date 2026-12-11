"""
Floating chatbot (Phase 17): deterministic intent + entity parser -> database retrieval -> composer.

Pipeline
  parse(text)            offline; finds the intent, skills, budget (INR/USD, k/lakh), remote flag, job-vs-project scope
  retrieve (per intent)  every listing, price and id comes from the DATABASE only
  compose                rule-based text; when an LLM provider is configured it only REPHRASES the already-retrieved
                         facts (or answers open career questions). Any LLM failure/429 silently falls back to rules.

Privacy: prompts carry public listing facts and the signed-in user's own skill list only. Never e-mail, password,
phone, other users' private data. llm_service.scrub() is applied again on the way out.
Role gating: freelancer-only intents (skill gap, recommend projects...) and client-only intents (find freelancers...)
are refused for the other role. Clients only ever see their own projects; freelancers appear with public fields only.
Result cards: {type, id, title, url, budget_text, skills, score} - rendered in the browser with textContent.
"""

import logging
import re
import statistics

from flask import url_for

from config import Config
from utils.common import clean_str, to_oid, utcnow
from utils.currency import rate_note, to_default_currency, usd_to_inr, inr_to_usd
from utils.db import get_db

logger = logging.getLogger(__name__)

MAX_LEN = 500
MAX_CARDS = 5

SUGGESTIONS = {
    "FREELANCER": ["Find Python projects under ₹20,000", "Recommend remote Machine Learning jobs",
                   "What skills am I missing for this project?", "Which skills should I learn next?",
                   "Tips to improve my profile", "How does the platform work?"],
    "CLIENT": ["Find freelancers with Flask and MongoDB experience", "Recommend freelancers for my project",
               "Help me write a project description", "Suggest skills for a web app project",
               "Estimate a budget for my project", "How does hiring work?"],
}

FAQ = [
    (("apply", "application", "proposal"), "Freelancers open a project and use Apply: write a proposal (30-5000 characters), a price and a duration. "
     "You can withdraw a PENDING application from My Applications. Clients review applications and mark them shortlisted, accepted or rejected."),
    (("recommend", "score", "match"), "Recommendations combine skill overlap, text similarity of descriptions, experience, budget fit and category "
     "(freelancer view) into a 0-100 match. Dataset jobs are real Upwork postings in USD; platform projects use INR."),
    (("dataset", "upwork", "api job", "usd"), "Dataset jobs come from a read-only Upwork export and are shown in USD. Platform projects are in INR. "
     "Converted figures use an approximate configured rate, not a live one."),
    (("resume", "cv"), "Upload a PDF/DOCX resume under Resume to extract skills, review them and update your profile. Files are private to you."),
    (("message", "chat"), "Messaging opens between a client and a freelancer from a profile or application; unread counts show in the navbar."),
    (("review", "rating"), "After a project is completed, client and freelancer can leave reviews; ratings feed profile averages."),
    (("workspace", "milestone", "task"), "Once a freelancer is accepted, a project workspace holds milestones, tasks and status changes for both sides."),
    (("password", "verify", "email", "account", "delete"), "Account settings cover e-mail verification, password reset, privacy, blocking and account deletion."),
    (("budget", "estimate"), "The Budget tool estimates a range from similar projects; the chatbot gives a baseline from platform medians when needed."),
    (("assistant", "writing", "cover letter"), "The Writing Assistant drafts proposals, cover letters, bios and project descriptions. It never submits anything for you."),
]
CAREER_PATHS_HINT = ("career", "become", "path", "roadmap", "grow", "future", "switch")


# --------------------------------------------------------------------------- parsing
_BUDGET = re.compile(
    r"(?P<pre>under|below|less than|max(?:imum)?|up to|within|upto|<=?|over|above|at least|min(?:imum)?|more than|>=?|around|about)?\s*"
    r"(?P<cur>₹|rs\.?|inr|\$|usd)?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<mult>k|lakhs?|lacs?|lac|m|million)?\b\s*(?P<cur2>inr|rs|usd|dollars?|rupees?)?",
    re.I)


def parse_budget(text):
    """-> dict(min,max,currency,currency_explicit) in the stated currency, or None. 'under Rs 20k' -> max 20000 INR."""
    text = (text or "").replace("₹", "₹")
    for m in _BUDGET.finditer(text):
        pre, cur, cur2 = (m.group("pre") or "").lower(), (m.group("cur") or "").lower(), (m.group("cur2") or "").lower()
        mult = (m.group("mult") or "").lower()
        if not (pre or cur or cur2 or mult):
            continue                                   # a bare number is not a budget (could be "5 years")
        try:
            value = float(m.group("num").replace(",", ""))
        except ValueError:
            continue
        value *= {"k": 1e3, "m": 1e6, "million": 1e6}.get(mult, 1e5 if mult.startswith(("lakh", "lac")) else 1)
        usd = cur in ("$", "usd") or cur2 in ("usd", "dollar", "dollars")
        currency = "USD" if usd else "INR"
        out = {"min": None, "max": None, "currency": currency, "currency_explicit": bool(cur or cur2)}
        if pre in ("over", "above", "at least", "min", "minimum", "more than", ">", ">="):
            out["min"] = value
        elif pre in ("around", "about"):
            out["min"], out["max"] = value * 0.8, value * 1.2
        else:
            out["max"] = value
        return out
    return None


def _skills_in(text):
    try:
        from ml.preprocessing import clean_text as pre
        from ml.skill_extractor import extract_skills
        found = extract_skills(pre(text or ""))
    except Exception:
        found = []
    return list(dict.fromkeys(found))


_STOP = set("find search look for show me list browse recommend suggest any get available open all some the a an and or with in on at to of "
            "under below over above than less more about around please can you i need want projects project jobs job gigs gig work postings "
            "posting remote freelancer freelancers developer developers upwork is are my that have has experience".split())


def _keywords(low):
    words = re.findall(r"[a-z][a-z+#.]{2,}", re.sub(r"[₹$]\s*[\d,.]+\s*\w*", " ", low))
    return [w for w in words if w not in _STOP][:4]


def parse(text):
    low = (text or "").lower()
    budget = parse_budget(text)
    skills = _skills_in(text)
    entities = {"skills": skills, "keywords": [] if skills else _keywords(low), "budget": budget, "remote": bool(re.search(r"\bremote\b|work from home|wfh", low)),
                "scope": "jobs" if re.search(r"\bjobs?\b|postings?|upwork", low) else
                         "projects" if re.search(r"\bprojects?\b|\bgigs?\b", low) else None}
    has = lambda *words: any(re.search(r"\b" + w, low) for w in words)
    intent = "unknown"
    if re.fullmatch(r"\s*(hi|hello|hey|hola|good (morning|afternoon|evening)|help)[!. ]*", low):
        intent = "greeting"
    elif has("missing", "skill gap", "lack", "gap") and has("skill", "project", "gap"):
        intent = "skill_gap"
    elif has("explain", "why") and has("score", "match", "recommend", "compatib"):
        intent = "explain_compat" if has("compatib") else "explain_score"
    elif has("compatib", "how well does", "good fit"):
        intent = "explain_compat"
    elif has("estimate", "how much should", "budget for", "what budget", "price my", "cost of"):
        intent = "budget"
    elif has("write", "draft", "help me (write|describe)") and has("description", "posting", "project post"):
        intent = "write_description"
    elif has("suggest", "which", "what", "recommend") and has("skills? (for|to add|needed)", "skills? should .* (list|add|require)") \
            and not has("learn\\b"):
        intent = "suggest_skills"
    elif has("learn\\b", "upskill", "in demand", "in-demand", "demand", "trending", "study") and has("skill", "learn\\b", "demand", "trending"):
        intent = "skills_to_learn"
    elif has("find", "search", "look for", "show", "need", "hire", "recommend", "suggest", "get me", "who") and \
            has("freelancers?", "developers?", "designers?", "engineers?", "experts?", "people", "talent"):
        intent = "recommend_freelancers" if has("recommend", "for my project", "best") and not skills and not has("with") else "find_freelancers"
    elif has("profile") and has("tip", "improve", "better", "complete", "optimi", "advice"):
        intent = "profile_tips"
    elif has(*CAREER_PATHS_HINT):
        intent = "career"
    elif has("find", "search", "look for", "show", "list", "browse", "recommend", "suggest", "any", "get me", "available", "open") and \
            (has("jobs?", "projects?", "gigs?", "work", "postings?", "opportunit") or skills) and not has("my project"):
        if has("recommend", "for me", "best for") and not skills and not entities["remote"] and not budget and entities["scope"] != "jobs":
            intent = "recommend_projects"
        else:
            intent = "find_listings"
    elif has("how (do|does|can|to)", "what is", "what's", "where", "can i", "faq", "work") and any(
            any(k in low for k in keys) for keys, _ in FAQ):
        intent = "faq"
    elif skills and entities["scope"]:
        intent = "find_listings"
    return {"intent": intent, "entities": entities, "text": text}


# --------------------------------------------------------------------------- cards
def _fmt_money(amount, currency):
    return ("₹" if currency == "INR" else "$") + f"{amount:,.0f}"


def project_budget_text(doc):
    budget = doc.get("budget")
    if not isinstance(budget, (int, float)) or budget <= 0:
        return "Budget not stated"
    suffix = "/h" if (doc.get("budget_type") or "").upper() == "HOURLY" else ""
    return f"{_fmt_money(budget, Config.DEFAULT_CURRENCY)}{suffix}"


def job_budget_text(doc):
    def pos(v):
        return v if isinstance(v, (int, float)) and v > 0 else None
    if doc.get("is_hourly"):
        lo, hi = pos(doc.get("hourly_low")), pos(doc.get("hourly_high"))
        if lo and hi:
            return f"${lo:g}-${hi:g}/h (about {_fmt_money(usd_to_inr(lo), 'INR')}-{_fmt_money(usd_to_inr(hi), 'INR')}/h)"
        if lo or hi:
            return f"${(hi or lo):g}/h (about {_fmt_money(usd_to_inr(hi or lo), 'INR')}/h)"
    elif pos(doc.get("budget")):
        return f"${doc['budget']:,.0f} fixed (about {_fmt_money(usd_to_inr(doc['budget']), 'INR')})"
    return "Budget not stated"


def _link(endpoint, **values):
    try:
        return url_for(endpoint, **values)
    except Exception:
        return None


def project_card(doc, score=None, skills=None):
    return {"type": "project", "id": str(doc["_id"]), "title": doc.get("title") or "Untitled project",
            "url": _link("projects.view", project_id=str(doc["_id"])), "budget_text": project_budget_text(doc),
            "skills": list(skills if skills is not None else doc.get("required_skills") or [])[:8], "score": score}


def job_card(doc, skills, score=None):
    return {"type": "job", "id": str(doc["_id"]), "title": doc.get("title") or "Untitled job",
            "url": _link("jobs.detail", job_id=str(doc["_id"])), "budget_text": job_budget_text(doc),
            "skills": list(skills or [])[:8], "score": score}


def freelancer_card(user_id, name, profile, score=None):
    rate = profile.get("hourly_rate")
    return {"type": "freelancer", "id": str(user_id), "title": f"{name or 'Freelancer'}" + (f" - {profile['professional_title']}" if profile.get("professional_title") else ""),
            "url": _link("freelancers.public_profile", user_id=str(user_id)),
            "budget_text": (f"{_fmt_money(rate, Config.DEFAULT_CURRENCY)}/h" if isinstance(rate, (int, float)) and rate > 0 else "Rate not stated"),
            "skills": list(profile.get("skills") or [])[:8], "score": score}


def _overlap(wanted, have):
    from services.skillgap_service import analyze_gap
    return analyze_gap(have, wanted)


def _pct(wanted, have):
    return int(round(_overlap(wanted, have)["match_percent"])) if wanted else None


# --------------------------------------------------------------------------- retrieval
def _regex(term):
    return {"$regex": re.escape(term), "$options": "i"}


def search_listings(ent, scope=None):
    """-> (cards, notes). projects: platform (INR, OPEN); jobs: api_jobs (USD, read-only)."""
    db = get_db()
    skills, budget = ent["skills"], ent["budget"]
    scope = scope or ent.get("scope")
    cards, notes = [], []
    lo = hi = None
    if budget:
        lo = to_default_currency(budget["min"], budget["currency"]) if budget["min"] is not None else None
        hi = to_default_currency(budget["max"], budget["currency"]) if budget["max"] is not None else None

    if scope in (None, "projects", "jobs"):
        q = {"status": "OPEN"}
        ands = []
        kws = ent.get("keywords") or []
        if kws and not skills:
            ands.append({"$and": [{"$or": [{"title": _regex(k)}, {"description": _regex(k)}]} for k in kws]})
        if skills:
            ands.append({"$or": [{"required_skills": {"$in": [re.compile("^" + re.escape(s) + "$", re.I) for s in skills]}},
                                 {"title": {"$in": [re.compile(re.escape(s), re.I) for s in skills]}}]})
        if ent["remote"]:
            ands.append({"$or": [{"location": _regex("remote")}, {"title": _regex("remote")}, {"description": _regex("remote")}]})
        if lo is not None or hi is not None:
            rng = {}
            if lo is not None:
                rng["$gte"] = lo
            if hi is not None:
                rng["$lte"] = hi
            ands.append({"budget": rng})
        if ands:
            q["$and"] = ands
        for doc in db.projects.find(q).sort("created_at", -1).limit(40):
            if skills and not _pct(skills, doc.get("required_skills") or []):
                if not any(s.lower() in (doc.get("title") or "").lower() for s in skills):
                    continue
            cards.append(project_card(doc, _pct(skills, doc.get("required_skills") or [])))
        cards.sort(key=lambda c: -(c["score"] or 0))
        cards = cards[:MAX_CARDS]

    if scope in (None, "jobs") and len(cards) < MAX_CARDS:
        cards += _search_jobs(ent, lo, hi, MAX_CARDS - len(cards), notes)
    if any(c["type"] == "job" for c in cards):
        notes.append(rate_note())
    return cards, notes


def _search_jobs(ent, lo, hi, room, notes):
    db = get_db()
    skills = ent["skills"]
    q = {}
    ands = []
    terms = list(skills) or []
    kws = ent.get("keywords") or []
    if kws and not skills:
        ands.append({"$and": [{"$or": [{"title": _regex(k)}, {"description": _regex(k)}]} for k in kws]})
    if terms:
        ands.append({"$or": [{"title": _regex(t)} for t in terms] + [{"description": _regex(t)} for t in terms]})
    if ent["remote"]:
        ands.append({"$or": [{"title": _regex("remote")}, {"description": _regex("remote")}, {"location": _regex("remote")}]})
    if lo is not None or hi is not None:
        usd_lo = inr_to_usd(lo) if lo is not None else None
        usd_hi = inr_to_usd(hi) if hi is not None else None
        rng, hrng = {}, {}
        if usd_lo is not None:
            rng["$gte"] = hrng["$gte"] = usd_lo
        if usd_hi is not None:
            rng["$lte"] = hrng["$lte"] = usd_hi
        ands.append({"$or": [{"budget": rng}, {"hourly_low": hrng}]})
    if not ands:
        return []
    if ands:
        q["$and"] = ands
    out = []
    for doc in db.api_jobs.find(q).sort("published_date", -1).limit(room * 4):
        processed = db.ml_processed_jobs.find_one({"source_id": doc["_id"]}, {"listed_skills": 1, "extracted_skills": 1}) or {}
        jskills = list(dict.fromkeys(list(processed.get("listed_skills") or []) + list(processed.get("extracted_skills") or [])))
        if not jskills:
            jskills = _skills_in(f"{doc.get('title', '')} {str(doc.get('description') or '')[:1500]}")
        out.append(job_card(doc, jskills, _pct(skills, jskills) if skills else None))
    out.sort(key=lambda c: -(c["score"] or 0))
    return out[:room]


def freelancer_skills(user_id):
    prof = get_db().freelancers.find_one({"user_id": to_oid(user_id)}, {"skills": 1, "professional_title": 1, "bio": 1,
                                                                      "experience_years": 1, "location": 1, "hourly_rate": 1,
                                                                      "portfolio": 1, "category": 1}) or {}
    return prof


def find_freelancers(ent):
    """Public fields only. Every wanted skill must be on the profile (AND)."""
    db = get_db()
    skills = ent["skills"]
    if not skills:
        return []
    q = {"$and": [{"skills": {"$regex": "^" + re.escape(s) + "$", "$options": "i"}} for s in skills]}
    out = []
    for prof in db.freelancers.find(q).limit(30):
        user = db.users.find_one({"_id": prof["user_id"], "role": "FREELANCER"}, {"name": 1})
        if not user:
            continue
        out.append(freelancer_card(prof["user_id"], user.get("name"), prof, _pct(skills, prof.get("skills") or [])))
    out.sort(key=lambda c: (-(c["score"] or 0), c["title"].lower()))
    return out[:MAX_CARDS]


def _own_projects(client_id):
    return list(get_db().projects.find({"client_id": to_oid(client_id)}).sort("created_at", -1).limit(20))


def _resolve_project(user_id, role, text, context):
    """Project the question is about: named in text, passed as context, or last seen in history. Authorised."""
    db = get_db()
    ids = []
    if context and context.get("project_id"):
        ids.append(context["project_id"])
    last = db.chatbot_history.find({"user_id": to_oid(user_id), "role": "assistant", "project_id": {"$ne": None}}) \
        .sort("created_at", -1).limit(1)
    for row in last:
        ids.append(row.get("project_id"))
    for pid in ids:
        oid = to_oid(pid)
        doc = db.projects.find_one({"_id": oid}) if oid else None
        if doc and (role == "FREELANCER" or str(doc.get("client_id")) == str(user_id)):
            return doc
    low = (text or "").lower()
    pool = _own_projects(user_id) if role == "CLIENT" else list(db.projects.find({"status": "OPEN"}).limit(100))
    for doc in pool:
        if doc.get("title") and doc["title"].lower() in low:
            return doc
    if role == "CLIENT" and len(pool) == 1:
        return pool[0]
    return None


# --------------------------------------------------------------------------- LLM phrasing
SYSTEM = ("You are the FreelanceMatch assistant. Use ONLY the facts provided. Never invent listings, prices, ids, links or "
          "people. Keep answers under 120 words, plain text, no markdown tables.")


def _llm_phrase(question, facts_text, rule_text):
    """-> (text, provider, used_fallback, error_kind). Falls back to rule_text on any problem."""
    from services import llm_service
    if llm_service.configured_provider() == "none":
        return rule_text, "none", True, None
    prompt = f"User question: {question}\n\nFACTS (already retrieved from the database; do not add others):\n{facts_text}\n\n" \
             f"Write a short helpful reply that only refers to these facts."
    res = llm_service.generate(prompt, system=SYSTEM, max_tokens=300)
    if res.used_fallback or not res.text:
        return rule_text, res.provider, True, res.error_kind
    return res.text, res.provider, False, None


def _facts_for_cards(cards):
    return "\n".join(f"- {c['type']}: {c['title']} | {c['budget_text']} | skills: {', '.join(c['skills']) or 'n/a'}"
                     + (f" | match {c['score']}%" if c.get("score") is not None else "") for c in cards)


# --------------------------------------------------------------------------- answers
def _reply(text, cards=None, intent="unknown", notes=None, project_id=None, provider="none", used_fallback=True,
           error_kind=None, llm_used=False):
    return {"text": text, "cards": cards or [], "intent": intent, "notes": notes or [], "project_id": project_id,
            "provider": provider if llm_used else "none", "used_fallback": not llm_used, "error_kind": error_kind,
            "mode": "llm" if llm_used else "rules"}


def _listing_text(cards, ent, notes):
    if not cards:
        wanted = ", ".join(ent["skills"]) or "your search"
        return (f"I found no matching listings for {wanted}"
                + (" under that budget" if ent["budget"] else "") + ". Try fewer filters or a related skill.")
    kinds = {c["type"] for c in cards}
    label = "projects and dataset jobs" if len(kinds) > 1 else "dataset jobs" if kinds == {"job"} else "projects"
    return f"I found {len(cards)} matching {label}" + (f" for {', '.join(ent['skills'])}" if ent["skills"] else "") + "."


def answer(user_id, role, text, context=None):
    """Main entry. -> reply dict. Role ADMIN gets nothing."""
    context = context or {}
    if role not in ("FREELANCER", "CLIENT"):
        return _reply("The assistant is available to clients and freelancers.", intent="denied")
    p = parse(text)
    intent, ent = p["intent"], p["entities"]
    handler = HANDLERS.get(intent)
    if handler is None:
        return _fallback_unknown(user_id, role, text, ent)
    return handler(user_id, role, text, ent, context)


def _deny(intent, who):
    return _reply(f"That is only available to {who}s.", intent=intent)


def _h_greeting(uid, role, text, ent, ctx):
    return _reply("Hi! I can search projects and jobs, explain matches and scores, point out skill gaps and answer questions "
                  "about the platform. Try one of the quick replies below.", intent="greeting")


def _h_listings(uid, role, text, ent, ctx):
    cards, notes = search_listings(ent)
    rule = _listing_text(cards, ent, notes)
    text_out, provider, fb, err = (rule, "none", True, None)
    if cards:
        text_out, provider, fb, err = _llm_phrase(text, _facts_for_cards(cards), rule)
    return _reply(text_out, cards, "find_listings", notes, provider=provider, used_fallback=fb, error_kind=err, llm_used=not fb)


def _h_recommend_projects(uid, role, text, ent, ctx):
    if role != "FREELANCER":
        return _deny("recommend_projects", "freelancer")
    try:
        from services import hybrid_service as hs
        recs = hs.recommend_projects_for_freelancer(uid, 5, "hybrid", "projects")
        recs = recs if isinstance(recs, list) else (recs or {}).get("items", [])
    except Exception:
        recs = None
    if not recs:
        try:
            from services.freelancer_recommendation_service import recommend_projects_for_freelancer
            recs = recommend_projects_for_freelancer(uid, 5, load_model=False, store=False)
        except Exception:
            logger.exception("recommend_projects failed")
            recs = []
    cards = []
    for r in recs[:MAX_CARDS]:
        pid = r.get("project_id") or r.get("id")
        doc = get_db().projects.find_one({"_id": to_oid(pid)}) if to_oid(pid) else None
        if doc:
            pct = r.get("match_percent")
            cards.append(project_card(doc, int(pct) if isinstance(pct, (int, float)) else None))
    if not cards:
        return _reply("I have no recommendations yet. Add skills and a title to your profile (or upload a resume) so I can match "
                      "you with open projects.", intent="recommend_projects")
    rule = f"Here are {len(cards)} open projects that best match your profile."
    t, prov, fb, err = _llm_phrase(text, _facts_for_cards(cards), rule)
    return _reply(t, cards, "recommend_projects", provider=prov, used_fallback=fb, error_kind=err, llm_used=not fb)


def _h_find_freelancers(uid, role, text, ent, ctx):
    if role != "CLIENT":
        return _deny("find_freelancers", "client")
    if not ent["skills"]:
        return _reply("Which skills should the freelancers have? For example: \"Find freelancers with Flask and MongoDB experience\".",
                      intent="find_freelancers")
    cards = find_freelancers(ent)
    if not cards:
        return _reply(f"No freelancer has all of: {', '.join(ent['skills'])}. Try fewer skills.", intent="find_freelancers")
    rule = f"I found {len(cards)} freelancer{'s' if len(cards) != 1 else ''} with {', '.join(ent['skills'])} on their profile."
    t, prov, fb, err = _llm_phrase(text, _facts_for_cards(cards), rule)
    return _reply(t, cards, "find_freelancers", notes=["Only public profile fields are shown."], provider=prov,
                  used_fallback=fb, error_kind=err, llm_used=not fb)


def _h_recommend_freelancers(uid, role, text, ent, ctx):
    if role != "CLIENT":
        return _deny("recommend_freelancers", "client")
    project = _resolve_project(uid, role, text, ctx)
    if not project:
        names = [p["title"] for p in _own_projects(uid)[:5]]
        return _reply("Which of your projects is this for? " + ("Mention its title: " + "; ".join(names) if names else
                      "You have no projects yet - post one first."), intent="recommend_freelancers")
    recs = None
    try:
        from services import hybrid_service as hs
        recs = hs.recommend_freelancers_for_project(str(project["_id"]), 5, "hybrid")
        recs = recs if isinstance(recs, list) else (recs or {}).get("items", [])
    except Exception:
        recs = None
    if not recs:
        from services.recommendation_service import recommend_freelancers_for_project
        recs = recommend_freelancers_for_project(str(project["_id"]), 5, load_model=False, store=False)
    cards = []
    for r in recs[:MAX_CARDS]:
        fid = r.get("freelancer_id") or r.get("id")
        prof = get_db().freelancers.find_one({"user_id": to_oid(fid)}) if to_oid(fid) else None
        user = get_db().users.find_one({"_id": to_oid(fid), "role": "FREELANCER"}, {"name": 1}) if to_oid(fid) else None
        if prof and user:
            cards.append(freelancer_card(fid, user.get("name"), prof, int(r.get("match_percent") or 0)))
    rule = (f"Top matches for \"{project['title']}\":" if cards else
            f"No freelancer matches \"{project['title']}\" yet; try adding more required skills.")
    return _reply(rule, cards, "recommend_freelancers", project_id=str(project["_id"]))


def _h_skill_gap(uid, role, text, ent, ctx):
    if role != "FREELANCER":
        return _deny("skill_gap", "freelancer")
    project = _resolve_project(uid, role, text, ctx)
    if not project:
        return _reply("Which project do you mean? Open a project page and ask again, or mention its title.", intent="skill_gap")
    mine = freelancer_skills(uid).get("skills") or []
    required = project.get("required_skills") or []
    gap = _overlap(required, mine)
    if gap["empty"]:
        return _reply(f"\"{project['title']}\" lists no required skills, so there is nothing to compare.", intent="skill_gap",
                      project_id=str(project["_id"]))
    msg = (f"For \"{project['title']}\" you match {gap['match_percent']:g}% of the required skills. "
           + (f"You have: {', '.join(gap['matching'])}. " if gap["matching"] else "")
           + (f"Missing: {', '.join(gap['missing'])}." if gap["missing"] else "You have every required skill."))
    return _reply(msg, [project_card(project, int(gap["match_percent"]), gap["missing"])], "skill_gap",
                  notes=["Cards show the MISSING skills for this project."], project_id=str(project["_id"]))


def _h_explain_score(uid, role, text, ent, ctx):
    project = _resolve_project(uid, role, text, ctx)
    if not project:
        return _reply("Which project should I explain the score for? Mention its title or open its page first.", intent="explain_score")
    return _explain(uid, role, project, "explain_score")


def _h_explain_compat(uid, role, text, ent, ctx):
    project = _resolve_project(uid, role, text, ctx)
    if not project:
        return _reply("Which project? Mention its title" + (" and I will compare it with your top candidate." if role == "CLIENT" else "."),
                      intent="explain_compat")
    return _explain(uid, role, project, "explain_compat")


def _explain(uid, role, project, intent):
    pid = str(project["_id"])
    if role == "FREELANCER":
        from services import freelancer_recommendation_service as frs
        freelancer = frs.load_freelancer(get_db(), to_oid(uid))
        if not freelancer or not frs.profile_is_ready(freelancer):
            return _reply("Add skills to your profile first; then I can explain how you score for projects.", intent=intent, project_id=pid)
        ranked, _ = frs.rank_projects(freelancer, [project], None)
        if not ranked:
            gap = _overlap(project.get("required_skills") or [], freelancer.get("skills") or [])
            return _reply(f"\"{project['title']}\" is not a relevant match for your skills (skill match {gap['match_percent']:g}%).",
                          intent=intent, project_id=pid)
        rec = ranked[0]
        exp = None
        try:
            from services import hybrid_service as hs
            exp = hs.explain(rec)
        except Exception:
            try:
                from services.explainability_service import explain_freelancer_to_project
                exp = explain_freelancer_to_project(rec, freelancer, text_model_used=False)
            except Exception:
                exp = None
        body = rec.get("explanation") or ""
        if isinstance(exp, dict):
            body = exp.get("summary") or exp.get("text") or body
        elif isinstance(exp, str):
            body = exp
        msg = f"Your match for \"{project['title']}\" is {rec['match_percent']}%. {body}".strip()
        return _reply(msg, [project_card(project, rec["match_percent"])], intent, project_id=pid)
    if str(project.get("client_id")) != str(uid):
        return _reply("I can only explain compatibility for your own projects.", intent=intent)
    from services.recommendation_service import recommend_freelancers_for_project
    recs = recommend_freelancers_for_project(pid, 1, load_model=False, store=False)
    if not recs:
        return _reply(f"No freelancer is a relevant match for \"{project['title']}\" yet.", intent=intent, project_id=pid)
    rec = recs[0]
    prof = get_db().freelancers.find_one({"user_id": to_oid(rec["freelancer_id"])}) or {}
    card = freelancer_card(rec["freelancer_id"], rec.get("name"), prof, rec["match_percent"])
    return _reply(f"Top candidate for \"{project['title']}\": {rec['match_percent']}%. {rec.get('explanation') or ''}".strip(),
                  [card], intent, project_id=pid)


def _h_skills_to_learn(uid, role, text, ent, ctx):
    from services import skillgap_service as sg
    demand = sg.demand_stats()
    mine = freelancer_skills(uid).get("skills") or [] if role == "FREELANCER" else []
    have = {s.lower() for s in sg.canonical_map(mine)}
    top = [d for d in demand["skills"] if d["skill"].lower() not in have][:6]
    if not top:
        return _reply("I have no demand data yet.", intent="skills_to_learn")
    lines = ", ".join(f"{d['skill']} ({d['percent']:g}%)" for d in top)
    return _reply(f"Most requested skills you do not list yet: {lines}. Source: {demand['source_label']}, a sample of {demand['sample_size']} postings.",
                  intent="skills_to_learn", notes=["Percentages are the share of sampled postings that mention the skill."])


def _h_career(uid, role, text, ent, ctx):
    from services import skillgap_service as sg
    low = text.lower()
    path = next((k for k in sg.CAREER_PATHS if any(w in low for w in k.lower().replace("/", " ").split()[:1])), None)
    mine = freelancer_skills(uid).get("skills") or [] if role == "FREELANCER" else []
    if path:
        stages = "; ".join(f"{n}: {', '.join(s[:4])}" for n, s in sg.CAREER_PATHS[path])
        rule = f"A typical {path} path - {stages}."
    else:
        rule = "Popular paths here: " + ", ".join(sg.CAREER_PATHS) + ". Ask about one, e.g. \"career path for a Data Scientist\"."
    prompt_facts = f"Career paths (curated): {rule}\nUser skills: {', '.join(mine) or 'none listed'}"
    t, prov, fb, err = _llm_phrase(text, prompt_facts, rule)
    return _reply(t, intent="career", provider=prov, used_fallback=fb, error_kind=err, llm_used=not fb)


def _h_profile_tips(uid, role, text, ent, ctx):
    db = get_db()
    tips = []
    if role == "FREELANCER":
        prof = freelancer_skills(uid)
        if not prof.get("professional_title"):
            tips.append("Add a professional title.")
        if len(prof.get("skills") or []) < 5:
            tips.append("List at least 5 skills; recommendations rely on them.")
        if len(prof.get("bio") or "") < 120:
            tips.append("Write a bio of 2-3 sentences with real experience (the Writing Assistant can help).")
        if not prof.get("experience_years"):
            tips.append("State your years of experience.")
        if not prof.get("hourly_rate"):
            tips.append("Set an hourly rate.")
        if not prof.get("portfolio"):
            tips.append("Add portfolio items.")
        if not db.resumes.find_one({"user_id": to_oid(uid)}, {"_id": 1}):
            tips.append("Upload a resume to extract skills automatically.")
    else:
        prof = db.clients.find_one({"user_id": to_oid(uid)}) or {}
        if not prof.get("company_name"):
            tips.append("Add your company or organisation name.")
        if not _own_projects(uid):
            tips.append("Post a project with clear skills and a realistic budget.")
        tips.append("Write specific project descriptions with deliverables and a deadline.")
    msg = "Your profile looks complete." if not tips else "Ways to improve your profile: " + " ".join(f"({i}) {t}" for i, t in enumerate(tips, 1))
    return _reply(msg, intent="profile_tips")


def _h_faq(uid, role, text, ent, ctx):
    low = text.lower()
    for keys, answer_text in FAQ:
        if any(k in low for k in keys):
            return _reply(answer_text, intent="faq")
    return _reply("Ask me about applying, recommendations, the dataset jobs, resumes, messaging, reviews, workspaces or your account.", intent="faq")


def _h_write_description(uid, role, text, ent, ctx):
    if role != "CLIENT":
        return _deny("write_description", "client")
    try:
        from services import assistant_service as asv
        title = re.sub(r"(?i)^.*?(for|about)\s+", "", text).strip(" ?.")[:120] if re.search(r"(?i)\b(for|about)\b", text) else ""
        res = asv.generate(uid, role, "project_description", {"title": title, "skills": ", ".join(ent["skills"]), "details": ""})
        if res.get("ok"):
            return _reply("Here is a draft. Edit it, or open the Writing Assistant for more options:\n\n" + res["text"],
                          intent="write_description", notes=[res["origin_label"]])
    except Exception:
        logger.exception("write_description failed")
    return _reply("Tell me the project title and main skills (e.g. \"Help me write a project description for a Flask web app\"), "
                  "or open the Writing Assistant.", intent="write_description")


def _h_suggest_skills(uid, role, text, ent, ctx):
    try:
        from services import assistant_service as asv
        out = asv.skills_template({"title": text, "details": text, "skills": ", ".join(ent["skills"])})
    except Exception:
        out = ""
    if not out:
        return _reply("Describe the project (e.g. \"suggest skills for an online store\") and I will detect skills from it.", intent="suggest_skills")
    return _reply("Suggested skills for that project:\n" + out, intent="suggest_skills")


def _h_budget(uid, role, text, ent, ctx):
    project = _resolve_project(uid, role, text, ctx) if role == "CLIENT" else None
    title = project["title"] if project else text
    skills = (project.get("required_skills") if project else None) or ent["skills"]
    category = (project or {}).get("category")
    try:
        from services import budget_service as bs
        est = bs.estimate(title, (project or {}).get("description") or text, skills, (project or {}).get("budget_type") or "FIXED",
                          category, None, Config.DEFAULT_CURRENCY)
        if isinstance(est, dict) and est.get("available") and est.get("mid"):
            unit = est.get("unit") or Config.DEFAULT_CURRENCY
            return _reply(f"Estimated budget: {est.get('low'):,.0f} - {est.get('high'):,.0f} {unit} (typical {est.get('mid'):,.0f}). "
                          + " ".join(est.get("limitations") or []), intent="budget",
                          project_id=str(project["_id"]) if project else None)
    except Exception:
        pass
    q = {"status": "OPEN", "budget": {"$gt": 0}}
    if category:
        q["category"] = category
    values = [d["budget"] for d in get_db().projects.find(q, {"budget": 1}).limit(500) if isinstance(d.get("budget"), (int, float))]
    if skills and len(values) < 3:
        values = [d["budget"] for d in get_db().projects.find(
            {"budget": {"$gt": 0}, "required_skills": {"$in": [re.compile("^" + re.escape(s) + "$", re.I) for s in skills]}},
            {"budget": 1}).limit(500)]
    if not values:
        return _reply("There is not enough project data for a baseline estimate yet.", intent="budget")
    values.sort()
    mid = statistics.median(values)
    return _reply(f"Baseline estimate (median of {len(values)} platform projects" + (f" in {category}" if category else "") +
                  f"): about {_fmt_money(mid, Config.DEFAULT_CURRENCY)}, typical range {_fmt_money(values[len(values)//4], Config.DEFAULT_CURRENCY)}"
                  f" - {_fmt_money(values[(len(values)*3)//4], Config.DEFAULT_CURRENCY)}. This is a baseline, not a quote.",
                  intent="budget", notes=["Baseline from platform medians; the Budget tool gives a fuller estimate."])


def _fallback_unknown(uid, role, text, ent):
    """Open question: LLM only when configured, and only with generic facts + the user's own skills."""
    rule = ("I did not understand that. Try asking me to find projects or jobs, explain a match score, show missing skills, "
            "or tap a quick reply.")
    from services import llm_service
    if llm_service.configured_provider() == "none" or len(text) < 8:
        return _reply(rule, intent="unknown")
    mine = freelancer_skills(uid).get("skills") or [] if role == "FREELANCER" else []
    facts = f"Role: {role.lower()}\nUser skills: {', '.join(mine) or 'n/a'}\nThe app is a freelance marketplace; do not invent listings."
    t, prov, fb, err = _llm_phrase(text, facts, rule)
    return _reply(t, intent="unknown", provider=prov, used_fallback=fb, error_kind=err, llm_used=not fb)


HANDLERS = {
    "greeting": _h_greeting, "find_listings": _h_listings, "recommend_projects": _h_recommend_projects,
    "find_freelancers": _h_find_freelancers, "recommend_freelancers": _h_recommend_freelancers,
    "skill_gap": _h_skill_gap, "explain_score": _h_explain_score, "explain_compat": _h_explain_compat,
    "skills_to_learn": _h_skills_to_learn, "career": _h_career, "profile_tips": _h_profile_tips, "faq": _h_faq,
    "write_description": _h_write_description, "suggest_skills": _h_suggest_skills, "budget": _h_budget,
}


# --------------------------------------------------------------------------- history
def _scrub(text):
    from services.llm_service import scrub
    return scrub(text)[:MAX_LEN * 2]


def record(user_id, role_name, user_text, reply):
    """Store the exchange. Holds intent, provider, fallback flag and result ids; no keys, no prompts."""
    db, oid, now = get_db(), to_oid(user_id), utcnow()
    try:
        db.chatbot_history.insert_one({"user_id": oid, "role": "user", "text": _scrub(user_text), "created_at": now})
        db.chatbot_history.insert_one({
            "user_id": oid, "role": "assistant", "text": _scrub(reply["text"]), "intent": reply["intent"],
            "provider": reply["provider"], "used_fallback": reply["used_fallback"], "error_kind": reply.get("error_kind"),
            "result_ids": [c["id"] for c in reply["cards"]], "project_id": reply.get("project_id"), "created_at": now})
    except Exception:
        logger.exception("chat history write failed")


def history(user_id, limit=40):
    rows = get_db().chatbot_history.find({"user_id": to_oid(user_id)}).sort("created_at", -1).limit(limit)
    return [{"role": r["role"], "text": r.get("text", ""), "intent": r.get("intent")} for r in reversed(list(rows))]


def clear(user_id):
    return get_db().chatbot_history.delete_many({"user_id": to_oid(user_id)}).deleted_count
