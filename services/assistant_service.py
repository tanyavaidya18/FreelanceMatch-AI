"""
AI writing assistant (Phase 19): generation, rule-based analysis and saved drafts.

Origin of every result is explicit: "llm" (a configured provider wrote it), "template" (offline quality templates)
or "rules" (rule-based analysis of a pasted draft). The LLM is optional; without it (or when it errors / hits quota)
the template path is used automatically.

Honesty rules for freelancer text
  * Only facts from the freelancer's OWN profile are used (title, years, skills, bio, location, certifications ONLY
    if the profile has such a field). The LLM prompt says so and contains no e-mail/phone/password/name.
  * check_claims() post-checks any text and returns warnings for unsupported claims (years above the profile,
    certification/degree/award claims, skills mentioned that are neither on the profile nor in the target).
  * Templates never leave placeholders such as [Name] or {skill}; sections without data are simply omitted.
Nothing here submits anything: "Use in application form" only pre-fills the form for the user to review.
"""

import logging
import re

from utils.common import clean_str, clean_text, to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

TONES = ("professional", "friendly", "concise", "detailed")
FREELANCER_KINDS = ("proposal", "cover_letter", "improve_bio", "improve_proposal", "portfolio_desc")
CLIENT_KINDS = ("project_description", "requirements", "skills_list", "improve_posting", "interview_questions")
KIND_LABELS = {
    "proposal": "Proposal", "cover_letter": "Cover letter", "improve_bio": "Improved bio",
    "improve_proposal": "Proposal feedback", "portfolio_desc": "Portfolio description",
    "project_description": "Project description", "requirements": "Requirements",
    "skills_list": "Skills list", "improve_posting": "Improved posting", "interview_questions": "Interview questions",
}
RELATED = {
    "python": ["Django", "Flask", "FastAPI", "pandas", "SQL"], "flask": ["Python", "SQL", "REST API", "Docker"],
    "django": ["Python", "PostgreSQL", "REST API", "Docker"], "react": ["JavaScript", "HTML", "CSS", "Node.js"],
    "node.js": ["JavaScript", "MongoDB", "REST API"], "mongodb": ["Node.js", "Python", "Docker"],
    "machine learning": ["Python", "pandas", "scikit-learn", "SQL"], "wordpress": ["PHP", "HTML", "CSS"],
    "javascript": ["HTML", "CSS", "React", "Node.js"], "sql": ["PostgreSQL", "MySQL", "Python"],
}
_PLACEHOLDER = re.compile(r"\[[^\]\n]{1,50}\]|\{\{?[^}\n]{1,50}\}?\}|<[A-Z][A-Za-z ]{1,30}>")
_SUPPORT_CLAIMS = [
    (re.compile(r"(?i)\b(certified|certification|certificate)\b"), "mentions a certification"),
    (re.compile(r"(?i)\b(bachelor'?s?|master'?s?|ph\.?d|degree|diploma)\b"), "mentions a degree"),
    (re.compile(r"(?i)\b(award|awarded|award-winning)\b"), "mentions an award"),
]


# --------------------------------------------------------------------------- helpers
def _skills_in(text):
    try:
        from ml.preprocessing import clean_text as pre
        from ml.skill_extractor import extract_skills
        return extract_skills(pre(text or ""))
    except Exception:
        return []


def _join(items):
    items = [str(i) for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _years(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _fmt_years(value):
    return f"{value:g} year" + ("" if value == 1 else "s")


def _first_sentences(text, limit=240):
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (cut[:end + 1] if end > 60 else cut.rsplit(" ", 1)[0] + "...").strip()


def tone_of(value):
    value = (value or "").strip().lower()
    return value if value in TONES else "professional"


def profile_facts(user_id):
    """The freelancer's OWN profile facts. No e-mail, no password hash; name only for the sign-off."""
    db = get_db()
    oid = to_oid(user_id)
    user = db.users.find_one({"_id": oid}, {"name": 1}) if oid else None
    profile = (db.freelancers.find_one({"user_id": oid}) if oid else None) or {}
    certs = profile.get("certifications")
    if isinstance(certs, str):
        certs = [c.strip() for c in certs.split(",") if c.strip()]
    return {
        "name": (user or {}).get("name") or "", "title": (profile.get("professional_title") or "").strip(),
        "skills": [s for s in (profile.get("skills") or []) if isinstance(s, str)],
        "years": _years(profile.get("experience_years")), "bio": (profile.get("bio") or "").strip(),
        "location": (profile.get("location") or "").strip(), "category": (profile.get("category") or "").strip(),
        "certifications": list(certs or []), "portfolio": list(profile.get("portfolio") or [])[:5],
    }


# --------------------------------------------------------------------------- claim check
def check_claims(text, facts, target_skills=()):
    """Warnings for statements the profile does not support. Empty list = nothing suspicious found."""
    warnings = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", text or "", re.I):
        claimed = float(match.group(1))
        have = facts.get("years")
        if claimed > 60:
            continue
        if have is None:
            warnings.append(f'Mentions "{match.group(0)}" but your profile has no experience years.')
        elif claimed > have + 0.01:
            warnings.append(f'Mentions "{match.group(0)}" but your profile says {_fmt_years(have)}.')
    for pattern, label in _SUPPORT_CLAIMS:
        if pattern.search(text or ""):
            if label == "mentions a certification" and facts.get("certifications"):
                continue
            warnings.append(f"The text {label}, which your profile does not state. Remove it or add it to your profile first.")
    from services.skillgap_service import canonical_map
    known = set(canonical_map(facts.get("skills"))) | set(canonical_map(list(target_skills or [])))
    for skill in _skills_in(text):
        if skill.lower() not in known:
            warnings.append(f"Mentions {skill}, which is neither on your profile nor in the job requirements.")
    return list(dict.fromkeys(warnings))


# --------------------------------------------------------------------------- targets
def resolve_target(params):
    """-> (target dict | None, error). target = {type, id, title, description, skills}. Read-only."""
    db = get_db()
    kind = clean_str(params.get("target_type"), 10) or "paste"
    if kind == "project":
        doc = db.projects.find_one({"_id": to_oid(params.get("project_id"))}) if to_oid(params.get("project_id")) else None
        if not doc:
            return None, "Choose an existing project."
        skills = list(doc.get("required_skills") or []) or _skills_in(f"{doc.get('title', '')} {doc.get('description', '')}")
        return {"type": "project", "id": str(doc["_id"]), "title": doc.get("title") or "", "skills": skills,
                "description": doc.get("description") or ""}, None
    if kind == "job":
        oid = to_oid(params.get("job_id"))
        doc = db.api_jobs.find_one({"_id": oid}, {"title": 1, "description": 1}) if oid else None
        if not doc:
            return None, "Dataset job not found."
        processed = db.ml_processed_jobs.find_one({"source_id": oid}, {"listed_skills": 1, "extracted_skills": 1}) or {}
        skills = list(processed.get("listed_skills") or []) + list(processed.get("extracted_skills") or [])
        skills = skills or _skills_in(f"{doc.get('title', '')} {str(doc.get('description', ''))[:3000]}")
        return {"type": "job", "id": str(doc["_id"]), "title": doc.get("title") or "", "skills": list(dict.fromkeys(skills)),
                "description": str(doc.get("description") or "")}, None
    pasted = clean_text(params.get("pasted"), 4000)
    if len(pasted) < 20:
        return None, "Paste the job description (at least a sentence) or choose a project."
    return {"type": "paste", "id": None, "title": "", "skills": _skills_in(pasted), "description": pasted}, None


# --------------------------------------------------------------------------- templates
_OPEN = {
    "professional": ["I am writing to express my interest in {t}.", "I would like to apply for {t}."],
    "friendly": ["I just read about {t} and it caught my attention.", "Thanks for sharing {t}; I would love to help."],
    "concise": ["I am interested in {t}.", "I would like to help with {t}."],
    "detailed": ["I am writing to apply for {t}, and I have set out below how my background relates to it.",
                 "I read {t} carefully and would like to explain why I may be a good fit."],
}
_GREET = {"professional": "Hello,", "friendly": "Hi there,", "concise": "Hello,", "detailed": "Dear Hiring Manager,"}
_CLOSE = {
    "professional": "I would welcome the chance to discuss the details and agree a plan with you.",
    "friendly": "I would be happy to chat about it and answer any questions.",
    "concise": "Happy to discuss details.",
    "detailed": "Thank you for your time. I would be glad to discuss scope, timeline and expectations before starting.",
}
_APPROACH = {
    "detailed": "My approach would be to confirm the requirements with you first, deliver the work in clear steps with "
                "regular updates, and test it before handing it over.",
    "professional": "I would start by confirming requirements, then share progress regularly.",
    "friendly": "I like to check in early and often so there are no surprises.",
}


def _who(facts):
    parts = []
    if facts["title"]:
        parts.append(f"I work as a {facts['title']}")
    elif facts["skills"]:
        parts.append("I am a freelancer")
    if facts["years"]:
        parts.append(f"with {_fmt_years(facts['years'])} of experience" if parts else f"I have {_fmt_years(facts['years'])} of experience")
    return " ".join(parts) + "." if parts else ""


def _fit(facts, target):
    from services.skillgap_service import analyze_gap
    skills = facts["skills"][:8]
    if target["skills"]:
        gap = analyze_gap(facts["skills"], target["skills"])
        out = []
        if gap["matching"]:
            out.append(f"Of the skills this work calls for, I work with {_join(gap['matching'][:8])}.")
        elif skills:
            out.append(f"My profile skills are {_join(skills)}; they only partly overlap with the listed requirements, "
                       "and I would be upfront about that.")
        if gap["missing"]:
            out.append(f"I have not listed experience with {_join(gap['missing'][:5])} on my profile, "
                       "so I would be transparent about anything I would need to pick up.")
        return out
    return [f"My profile skills are {_join(skills)}."] if skills else []


def proposal_template(facts, target, tone, variant=0, cover=False):
    t = f'"{target["title"]}"' if target.get("title") else "your project"
    opening = _OPEN[tone][variant % len(_OPEN[tone])].format(t=t)
    if cover:
        opening = f"I am writing to apply for {t}." if tone != "friendly" else _OPEN["friendly"][variant % 2].format(t=t)
    paras = [_GREET[tone], "", opening]
    body = [_who(facts)] + _fit(facts, target)
    if tone in ("detailed", "professional") or cover:
        if facts["bio"]:
            body.append(f"In my own words: {_first_sentences(facts['bio'], 220)}")
    if facts["certifications"] and tone != "concise":
        body.append(f"Certifications on my profile: {_join(facts['certifications'][:4])}.")
    if facts["location"] and tone in ("detailed", "friendly"):
        body.append(f"I am based in {facts['location']}.")
    if tone == "concise":
        body = [b for b in body[:3] if b]
    paras.append(" ".join(b for b in body if b))
    if tone in _APPROACH and not cover:
        paras += ["", _APPROACH[tone]]
    paras += ["", _CLOSE[tone], "", "Best regards," if tone != "friendly" else "Thanks,", facts["name"] or ""]
    return "\n".join(paras).rstrip() + "\n"


def bio_template(facts, current, tone):
    sentences = []
    head = facts["title"] or ("Freelancer" if facts["skills"] else "")
    if head and facts["years"]:
        sentences.append(f"{head} with {_fmt_years(facts['years'])} of experience.")
    elif head:
        sentences.append(f"{head}.")
    if facts["skills"]:
        sentences.append(f"I work with {_join(facts['skills'][:8 if tone == 'detailed' else 5])}.")
    own = _first_sentences(current or facts["bio"], 300 if tone != "concise" else 120)
    if own and tone != "concise" or (tone == "concise" and not sentences):
        sentences.append(own if own.endswith((".", "!", "?")) else own + ".")
    if facts["location"] and tone in ("friendly", "detailed"):
        sentences.append(f"Based in {facts['location']}.")
    if tone == "friendly":
        sentences.append("Always happy to talk through your project.")
    return " ".join(sentences)


def portfolio_template(params, facts, tone):
    title = clean_str(params.get("title"), 120)
    details = clean_text(params.get("details"), 1200)
    skills = [s.strip() for s in clean_str(params.get("skills"), 300).split(",") if s.strip()] or _skills_in(details)
    lines = [title or "Project"]
    if details:
        lines.append(_first_sentences(details, 400 if tone == "detailed" else 200))
    if skills:
        lines.append(("Built with " if tone != "concise" else "Tech: ") + _join(skills[:8]) + ".")
    return "\n".join(x for x in lines if x)


def project_template(params, tone):
    title = clean_str(params.get("title"), 120)
    details = clean_text(params.get("details"), 1500)
    skills = [s.strip() for s in clean_str(params.get("skills"), 300).split(",") if s.strip()] or _skills_in(f"{title} {details}")
    category, budget = clean_str(params.get("category"), 60), clean_str(params.get("budget"), 40)
    intro = f"We are looking for a freelancer to help with {title}." if title else "We are looking for a freelancer to help with a new project."
    out = ["Overview", details if details else intro]
    if details and title:
        out[1] = f"{intro} {details}"
    if skills:
        out += ["", "What we are looking for"] + [f"- Hands-on experience with {s}" for s in skills[:10]]
    if tone != "concise":
        out += ["", "Deliverables", "- Working, tested results that match the description above",
                "- Short progress updates and a brief hand-over note"]
    if category:
        out += ["", f"Category: {category}"]
    if budget:
        out += ["", f"Budget: {budget}"]
    out += ["", "How to apply", "Send a short proposal that mentions similar work you have done and how long you expect this to take."]
    return "\n".join(out)


def requirements_template(params, tone):
    title = clean_str(params.get("title"), 120)
    details = clean_text(params.get("details"), 1500)
    skills = [s.strip() for s in clean_str(params.get("skills"), 300).split(",") if s.strip()] or _skills_in(f"{title} {details}")
    nice = [r for s in skills for r in RELATED.get(s.lower(), []) if r.lower() not in {x.lower() for x in skills}]
    out = ["Must have"] + ([f"- {s}" for s in skills[:10]] or ["- Relevant experience for this type of work"])
    if nice:
        out += ["", "Nice to have"] + [f"- {s}" for s in list(dict.fromkeys(nice))[:5]]
    out += ["", "Working agreement", "- Clear written communication", "- Updates at agreed milestones"]
    if tone == "detailed":
        out += ["- Work delivered with brief documentation", "- Availability to answer questions during the project"]
    return "\n".join(out)


def skills_template(params):
    title = clean_str(params.get("title"), 120)
    details = clean_text(params.get("details"), 1500)
    skills = _skills_in(f"{title} {details}") or [s.strip() for s in clean_str(params.get("skills"), 300).split(",") if s.strip()]
    if not skills:
        return None
    nice = list(dict.fromkeys(r for s in skills for r in RELATED.get(s.lower(), []) if r.lower() not in {x.lower() for x in skills}))
    out = ["Required: " + ", ".join(skills)]
    if nice:
        out.append("Often paired with these (optional): " + ", ".join(nice[:6]))
    out.append("Comma-separated for the project form: " + ", ".join(skills))
    return "\n".join(out)


def interview_template(params, tone):
    title = clean_str(params.get("title"), 120)
    skills = [s.strip() for s in clean_str(params.get("skills"), 300).split(",") if s.strip()] or _skills_in(f"{title} {params.get('details') or ''}")
    qs = ["Tell me about a recent project similar to this one. What was your role and what did you deliver?"]
    qs += [f"How have you used {s} in practice, and what would you do differently now?" for s in skills[:5]]
    qs += ["How do you estimate effort and agree on a timeline?", "How do you handle a requirement that changes mid-project?"]
    if tone in ("detailed", "professional"):
        qs += ["How do you test your work before delivery?", "What would you need from me in the first week?"]
    if tone == "concise":
        qs = qs[:4]
    return "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1))


def analyze_posting(draft):
    """Rule-based review of a project posting -> (suggestions, improved_text)."""
    text = " ".join((draft or "").split())
    words = len(text.split())
    skills = _skills_in(text)
    tips = []
    if words < 40:
        tips.append("Add more detail: aim for at least 80 words describing the goal, scope and outcome.")
    if len(skills) < 2:
        tips.append("Name the specific skills or tools needed (for example Python, Flask, MongoDB) so the right freelancers find it.")
    if not re.search(r"(?i)\b(budget|\$|₹|rs\.?|inr|usd|per hour|fixed)\b", text):
        tips.append("State a budget or budget range; postings with one attract more serious proposals.")
    if not re.search(r"(?i)\b(deadline|days?|weeks?|months?|timeline|by )\b", text):
        tips.append("Mention the expected timeline or deadline.")
    if not re.search(r"(?i)\b(deliver|deliverable|outcome|goal|result)\b", text):
        tips.append("Describe the deliverables, so freelancers know what 'done' looks like.")
    if text and text == text.upper():
        tips.append("Avoid writing in all capitals; it reads as shouting.")
    improved = ["Overview", text or "Describe your project here before improving it."]
    if skills:
        improved += ["", "Skills needed"] + [f"- {s}" for s in skills]
    improved += ["", "Deliverables", "- Working, tested results and a short hand-over note", "",
                 "How to apply", "Send a short proposal with similar work you have done and your estimated timeline."]
    return tips, "\n".join(improved)


def analyze_proposal(draft, facts):
    """Rule-based feedback on a pasted proposal (freelancer)."""
    text = (draft or "").strip()
    words = len(text.split())
    tips = []
    if len(text) < 30:
        tips.append("The application form needs at least 30 characters; a good proposal is usually 120-300 words.")
    elif words < 80:
        tips.append("Quite short. Add a sentence on why you fit and a sentence on how you would approach the work.")
    if words > 450:
        tips.append("Long proposals are rarely read to the end; try to stay under about 300 words.")
    if re.match(r"(?i)\s*(dear sir|to whom it may concern|hello sir)", text):
        tips.append("Generic opening. Reference the project by name instead.")
    if not _skills_in(text):
        tips.append("Mention the specific skills or tools you would use.")
    if not re.search(r"(?i)\b(days?|weeks?|months?|hours?|timeline|deadline)\b", text):
        tips.append("Give a time estimate.")
    if "?" not in text:
        tips.append("End with a question or a clear next step to invite a reply.")
    if text.count("!") > 3:
        tips.append("Too many exclamation marks; keep the tone calm and professional.")
    if re.search(r"[\w.+-]+@[\w-]+\.\w+|\+?\d[\d\s-]{9,}", text):
        tips.append("Remove contact details; keep communication on the platform.")
    sentences = [s for s in re.split(r"[.!?]\s+", text) if s]
    if sentences and sum(1 for s in sentences if s.strip().lower().startswith("i ")) > max(3, len(sentences) * .6):
        tips.append("Many sentences start with 'I'; focus more on the client's needs.")
    warnings = check_claims(text, facts)
    if not tips and not warnings:
        tips.append("No obvious problems found by the rule checks. Read it aloud once more before sending.")
    return tips, warnings


# --------------------------------------------------------------------------- generation
SYSTEM = ("You are a careful writing assistant for a freelance marketplace. Use ONLY the facts supplied in the prompt. "
          "Never invent qualifications, certifications, degrees, employers, awards, results or years of experience. "
          "If a fact is missing, leave it out. Do not use placeholders like [Name] or {skill}. Output plain text only, "
          "no markdown headings and no commentary.")


def _llm(kind, instruction, facts_block, tone, name=None):
    """-> (text|None, provider, error_kind). Prompt holds profile facts + target only; never e-mail/phone/password/name."""
    from services import llm_service
    prompt = f"Task: {instruction}\nTone: {tone}\n\n{facts_block}\n\nWrite only the requested text."
    result = llm_service.generate(prompt, system=SYSTEM, max_tokens=700)
    if result.used_fallback or _PLACEHOLDER.search(result.text):
        return None, result.provider, result.error_kind or "placeholder"
    text = result.text.strip()
    if name and kind in ("proposal", "cover_letter") and not re.search(r"(?i)(regards|thanks|sincerely)", text[-160:]):
        text += f"\n\nBest regards,\n{name}"
    return text, result.provider, None


def _facts_block(facts):
    lines = ["PROFILE (the only facts you may use):"]
    if facts["title"]:
        lines.append(f"- Professional title: {facts['title']}")
    if facts["years"]:
        lines.append(f"- Experience: {_fmt_years(facts['years'])}")
    lines.append("- Skills: " + (", ".join(facts["skills"][:20]) or "none listed"))
    if facts["bio"]:
        lines.append(f"- Bio: {facts['bio'][:600]}")
    if facts["location"]:
        lines.append(f"- Location: {facts['location']}")
    lines.append("- Certifications: " + (", ".join(facts["certifications"]) if facts["certifications"] else "none listed (do not mention any)"))
    return "\n".join(lines)


def _result(kind, text, origin, provider="none", warnings=(), suggestions=(), note=None, target=None):
    label = {"llm": f"Written by {provider}", "template": "Template (no AI provider used)", "rules": "Rule-based analysis"}[origin]
    return {"ok": True, "kind": kind, "kind_label": KIND_LABELS.get(kind, kind), "text": text, "origin": origin,
            "provider": provider if origin == "llm" else "none", "origin_label": label, "warnings": list(warnings),
            "suggestions": list(suggestions), "note": note, "target": target}


def generate(user_id, role, kind, params, variant=0):
    """-> result dict ({ok:False,error} on bad input). Role gating is enforced here as well as in the route."""
    allowed = FREELANCER_KINDS if role == "FREELANCER" else CLIENT_KINDS if role == "CLIENT" else ()
    if kind not in allowed:
        return {"ok": False, "error": "That tool is not available for your role.", "status": 403}
    tone = tone_of(params.get("tone"))
    variant = int(variant) if str(variant).isdigit() else 0
    note_fallback = None

    if role == "FREELANCER":
        facts = profile_facts(user_id)
        if kind in ("proposal", "cover_letter"):
            if not facts["skills"] and not facts["title"] and not facts["bio"]:
                return {"ok": False, "error": "Add skills or a title to your profile first, so the text only uses true facts about you.", "status": 400}
            target, error = resolve_target(params)
            if error:
                return {"ok": False, "error": error, "status": 400}
            block = (_facts_block(facts) + f"\n\nTARGET:\n- Title: {target['title'] or '(pasted description)'}\n"
                     f"- Required skills: {', '.join(target['skills'][:15]) or 'not listed'}\n- Description: {target['description'][:1500]}")
            what = "a job proposal" if kind == "proposal" else "a cover letter"
            text, provider, err = _llm(kind, f"Write {what} (about {'120' if tone == 'concise' else '250'} words) for the TARGET using only the PROFILE.",
                                       block, tone, facts["name"])
            if text:
                return _result(kind, text, "llm", provider, check_claims(text, facts, target["skills"]), target=_pub(target))
            note_fallback = _fallback_note(provider, err)
            text = proposal_template(facts, target, tone, variant, cover=(kind == "cover_letter"))
            return _result(kind, text, "template", warnings=check_claims(text, facts, target["skills"]), note=note_fallback, target=_pub(target))
        if kind == "improve_bio":
            current = clean_text(params.get("current_bio"), 1500) or facts["bio"]
            if not current and not facts["skills"] and not facts["title"]:
                return {"ok": False, "error": "Write a rough bio or add skills to your profile first.", "status": 400}
            text, provider, err = _llm(kind, "Rewrite the freelancer bio (max 90 words) in first person, using only the PROFILE and the CURRENT BIO.",
                                       _facts_block(facts) + f"\nCURRENT BIO: {current[:800]}", tone)
            if text:
                return _result(kind, text, "llm", provider, check_claims(text, facts))
            out = bio_template(facts, current, tone)
            return _result(kind, out, "template", warnings=check_claims(out, facts), note=_fallback_note(provider, err))
        if kind == "improve_proposal":
            draft = clean_text(params.get("draft"), 5000)
            if len(draft) < 10:
                return {"ok": False, "error": "Paste your draft proposal first.", "status": 400}
            tips, warnings = analyze_proposal(draft, facts)
            return _result(kind, draft, "rules", warnings=warnings, suggestions=tips)
        if kind == "portfolio_desc":
            if not clean_text(params.get("title"), 120) and not clean_text(params.get("details"), 1200):
                return {"ok": False, "error": "Enter a project title or a few details about it.", "status": 400}
            text, provider, err = _llm(kind, "Write a short portfolio description (max 80 words) using ONLY the details given.",
                                       f"DETAILS:\nTitle: {clean_str(params.get('title'), 120)}\nWhat I did: {clean_text(params.get('details'), 1200)}\n"
                                       f"Skills used: {clean_str(params.get('skills'), 300)}", tone)
            if text:
                return _result(kind, text, "llm", provider)
            return _result(kind, portfolio_template(params, facts, tone), "template", note=_fallback_note(provider, err))

    # client tools
    title = clean_str(params.get("title"), 120)
    details = clean_text(params.get("details"), 1500)
    if kind == "improve_posting":
        draft = clean_text(params.get("draft"), 5000)
        if len(draft) < 10:
            return {"ok": False, "error": "Paste your project posting first.", "status": 400}
        tips, improved = analyze_posting(draft)
        return _result(kind, improved, "template", suggestions=tips)
    if kind == "skills_list":
        text = skills_template(params)
        if not text:
            return {"ok": False, "error": "Describe the project (title or details) so skills can be detected, or list a few.", "status": 400}
        return _result(kind, text, "template")
    if not title and not details and not clean_str(params.get("skills"), 300):
        return {"ok": False, "error": "Enter a title, some details or skills first.", "status": 400}
    instruction = {"project_description": "Write a clear project posting a client can publish (max 200 words)",
                   "requirements": "List must-have and nice-to-have requirements as short lines",
                   "interview_questions": "Write 6 interview questions to ask freelancers"}[kind]
    block = (f"PROJECT FACTS:\nTitle: {title}\nDetails: {details}\nSkills: {clean_str(params.get('skills'), 300)}\n"
             f"Category: {clean_str(params.get('category'), 60)}\nBudget: {clean_str(params.get('budget'), 40)}\n"
             "Use only these facts; do not invent budgets, dates or company details.")
    text, provider, err = _llm(kind, instruction + ".", block, tone)
    if text:
        return _result(kind, text, "llm", provider)
    out = (project_template(params, tone) if kind == "project_description" else
           requirements_template(params, tone) if kind == "requirements" else interview_template(params, tone))
    return _result(kind, out, "template", note=_fallback_note(provider, err))


def _pub(target):
    return {"type": target["type"], "id": target["id"], "title": target["title"]}


def _fallback_note(provider, err):
    if err in (None, "no_provider", "no_key") or provider == "none":
        return None
    return {"quota": "The AI provider hit its quota, so a template was used.",
            "timeout": "The AI provider timed out, so a template was used."}.get(err, "The AI provider was unavailable, so a template was used.")


# --------------------------------------------------------------------------- saved content
_indexed = set()


def _col():
    db = get_db()
    col = db.saved_content
    if id(db) not in _indexed:
        try:
            col.create_index([("user_id", 1), ("created_at", -1)], name="saved_user")
            _indexed.add(id(db))
        except Exception:
            logger.exception("saved_content index creation failed")
    return col


def save_content(user_id, kind, text, origin="template", tone=None, target=None, title=None):
    text = clean_text(text, 8000)
    oid = to_oid(user_id)
    if not text or not oid or kind not in FREELANCER_KINDS + CLIENT_KINDS:
        return None
    target = target if isinstance(target, dict) else {}
    doc = {"user_id": oid, "kind": kind, "title": clean_str(title or target.get("title") or KIND_LABELS.get(kind, kind), 120),
           "text": text, "origin": origin if origin in ("llm", "template", "rules") else "template", "tone": tone_of(tone),
           "target": {"type": clean_str(target.get("type"), 10) or None, "id": clean_str(target.get("id"), 24) or None,
                      "title": clean_str(target.get("title"), 120)}, "created_at": utcnow()}
    return str(_col().insert_one(doc).inserted_id)


def list_saved(user_id, limit=50):
    oid = to_oid(user_id)
    return list(_col().find({"user_id": oid}).sort("created_at", -1).limit(limit)) if oid else []


def get_saved(user_id, content_id):
    """Only the owner's document; anyone else gets None."""
    oid, cid = to_oid(user_id), to_oid(content_id)
    return _col().find_one({"_id": cid, "user_id": oid}) if oid and cid else None


def delete_saved(user_id, content_id):
    oid, cid = to_oid(user_id), to_oid(content_id)
    return bool(oid and cid and _col().delete_one({"_id": cid, "user_id": oid}).deleted_count)


def get_draft_text(user_id, draft_id):
    """Proposal/cover-letter text of an OWNED draft (used to pre-fill the application form), else None."""
    doc = get_saved(user_id, draft_id)
    return doc["text"] if doc and doc.get("kind") in ("proposal", "cover_letter") else None
