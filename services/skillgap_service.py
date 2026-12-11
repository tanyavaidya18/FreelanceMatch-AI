"""
Skill gap analysis (Phase 18).

  analyze_gap(user_skills, required_skills)   canonical matching -> matching / missing / extra / match_percent
  demand_stats()                              most demanded skills in REAL postings (bounded sample + TTL cache)
  roadmap(...)                                personalised learning roadmap for a career interest
  readiness(...)                              job-readiness score with its exact formula
  save_report / list_reports / get_report / delete_report   `skill_gap_reports`

Matching is canonical: both sides go through the project's skill dictionary (ml/skill_extractor), so "ReactJS" ~
"React", "Postgres" ~ "PostgreSQL" and (extra rule below) "Node" ~ "Node.js". A skill the dictionary does not know is
compared case-insensitively as written.

match_percent = matching required skills / required skills x 100.

Nothing is invented: demand figures are counts over real documents, the curated career paths and resources are design
content (labelled as such in the UI) and resource links are restricted to a short allow-list of official domains.
"""

import logging
import threading
import time
from urllib.parse import urlparse

from services.recommendation_service import canonical_skill_map
from utils.common import to_oid, utcnow
from utils.db import get_db

logger = logging.getLogger(__name__)

# Extra aliases the dictionary lacks: people write "Node" for Node.js, "Express" for Express.js ...
_EXTRA_ALIASES = {"node": "Node.js", "express": "Express.js", "nest": "NestJS", "next": "Next.js",
                  "vue": "Vue.js", "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
                  "tailwind": "Tailwind CSS", "rest": "REST API", "restful api": "REST API", "restful apis": "REST API",
                  "k8s": "Kubernetes", "postgres sql": "PostgreSQL", "ci cd": "CI/CD", "ui ux": "UI/UX Design",
                  "excel": "Microsoft Excel", "scrum": "Agile/Scrum", "agile": "Agile/Scrum",
                  "bash": "Bash/Shell", "shell": "Bash/Shell", "golang": "Go", "ml": "Machine Learning",
                  "gcp": "Google Cloud", "dotnet": ".NET", "dot net": ".NET"}

MAX_SKILLS = 60
DEMAND_SAMPLE = 3000          # documents examined per refresh (never the full 53k collection)
DEMAND_TTL = 600              # seconds
DEMAND_TOP = 30


# ---------------------------------------------------------------------------
# Canonical matching
# ---------------------------------------------------------------------------
def canonical_map(skills):
    """{key: display} for a list/comma string of skills; capped at MAX_SKILLS."""
    if isinstance(skills, str):
        skills = skills.split(",")
    result = {}
    for raw in list(skills or [])[:MAX_SKILLS * 2]:
        if not isinstance(raw, str):
            continue
        norm = " ".join(raw.replace("_", " ").split()).strip()
        if not norm or len(norm) > 80:
            continue
        alias = _EXTRA_ALIASES.get(norm.lower())
        if alias:
            result.setdefault(alias.lower(), alias)
            continue
        for key, display in canonical_skill_map([norm]).items():
            alias = _EXTRA_ALIASES.get(key)
            if alias:
                key, display = alias.lower(), alias
            result.setdefault(key, display)
        if len(result) >= MAX_SKILLS:
            break
    return result


def analyze_gap(user_skills, required_skills):
    """
    Compare what the freelancer has with what is required.
    -> {matching, missing, extra, match_percent, required_count, user_count, empty}
    [Python, Flask, MongoDB] vs [Python, Flask, Docker, AWS] -> matching [Python, Flask], missing [Docker, AWS], 50.0
    """
    have, need = canonical_map(user_skills), canonical_map(required_skills)
    matching = [need[k] for k in need if k in have]
    missing = [need[k] for k in need if k not in have]
    extra = [have[k] for k in have if k not in need]
    percent = round(len(matching) / len(need) * 100, 1) if need else 0.0
    return {"matching": matching, "missing": missing, "extra": extra, "match_percent": percent,
            "required_count": len(need), "user_count": len(have), "empty": not need,
            "formula": "matching required skills / required skills x 100"}


# ---------------------------------------------------------------------------
# Demand statistics (bounded + cached)
# ---------------------------------------------------------------------------
_cache = {"data": None, "at": 0.0, "key": None}
_lock = threading.Lock()


def clear_cache():
    with _lock:
        _cache.update(data=None, at=0.0, key=None)


def _count_skills(rows):
    counts = {}
    for skills in rows:
        for skill in {s for s in skills if isinstance(s, str)}:
            counts[skill] = counts.get(skill, 0) + 1
    return counts


def _sample_processed(db, size):
    """Skill lists of a bounded sample of ml_processed_jobs (random sample, falling back to the first `size`)."""
    pipeline_tail = [{"$project": {"extracted_skills": 1, "_id": 0}}]
    try:
        docs = list(db.ml_processed_jobs.aggregate(
            [{"$match": {"skill_count": {"$gt": 0}}}, {"$sample": {"size": size}}] + pipeline_tail))
    except Exception:
        docs = list(db.ml_processed_jobs.find({"skill_count": {"$gt": 0}}, {"extracted_skills": 1, "_id": 0}).limit(size))
    return [d.get("extracted_skills") or [] for d in docs]


def _sample_api_jobs(db, size):
    from ml.preprocessing import clean_text
    from ml.skill_extractor import extract_skills
    rows = []
    for doc in db.api_jobs.find({}, {"title": 1, "description": 1}).limit(min(size, 1500)):   # read-only
        text = clean_text(f"{doc.get('title') or ''} . {str(doc.get('description') or '')[:2000]}")
        rows.append(extract_skills(text))
    return rows


def _sample_projects(db, size):
    return [d.get("required_skills") or [] for d in
            db.projects.find({}, {"required_skills": 1}).limit(min(size, 1000))]


def demand_stats(sample_size=DEMAND_SAMPLE, top=DEMAND_TOP, force=False):
    """
    Most demanded skills. Source order: ml_processed_jobs (real Upwork postings, already skill-extracted),
    api_jobs (skills extracted on the fly from a small sample), then platform projects.
    -> {source, source_label, sample_size, total_jobs, skills:[{skill,count,percent}], generated_at, cached}
    The sample is bounded (never the whole collection) and cached in memory for DEMAND_TTL seconds.
    """
    key = (sample_size, top)
    with _lock:
        if not force and _cache["data"] is not None and _cache["key"] == key and time.time() - _cache["at"] < DEMAND_TTL:
            return dict(_cache["data"], cached=True)
    db = get_db()
    source, label, rows, total = "none", "No postings available yet", [], 0
    attempts = (("ml_processed_jobs", "Real job postings (Upwork dataset, processed)", _sample_processed, "ml_processed_jobs"),
                ("api_jobs", "Real job postings (Upwork dataset)", _sample_api_jobs, "api_jobs"),
                ("platform_projects", "Platform projects (no dataset postings available)", _sample_projects, "projects"))
    for source_name, source_label, sampler, collection in attempts:
        try:
            rows = sampler(db, sample_size)
        except Exception:
            logger.exception("Demand sampling from %s failed", source_name)
            rows = []
        counts = _count_skills(rows)
        if counts:
            source, label = source_name, source_label
            try:
                total = db[collection].estimated_document_count()
            except Exception:
                total = len(rows)
            break
    counts = _count_skills(rows)
    n = len(rows)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    data = {"source": source, "source_label": label, "sample_size": n, "total_jobs": total,
            "skills": [{"skill": s, "count": c, "percent": round(c / n * 100, 1) if n else 0.0} for s, c in ranked],
            "generated_at": utcnow().isoformat(), "cached": False}
    with _lock:
        _cache.update(data=data, at=time.time(), key=key)
    return data


# ---------------------------------------------------------------------------
# Career paths (curated design content, not learned from data) and resources
# ---------------------------------------------------------------------------
CAREER_PATHS = {
    "Backend Developer": [("Foundations", ["Python", "SQL", "Git", "REST API"]),
                          ("Core", ["Flask", "Django", "PostgreSQL", "MongoDB", "Docker"]),
                          ("Advanced", ["Redis", "AWS", "CI/CD", "Microservices", "Kubernetes"])],
    "Frontend Developer": [("Foundations", ["HTML", "CSS", "JavaScript", "Git"]),
                           ("Core", ["React", "TypeScript", "Bootstrap", "REST API"]),
                           ("Advanced", ["Next.js", "Redux", "Unit Testing", "Tailwind CSS"])],
    "Full-Stack Developer": [("Foundations", ["HTML", "CSS", "JavaScript", "Git", "SQL"]),
                             ("Core", ["React", "Node.js", "Python", "MongoDB", "REST API"]),
                             ("Advanced", ["TypeScript", "Docker", "AWS", "CI/CD"])],
    "Data Scientist": [("Foundations", ["Python", "SQL", "Pandas", "NumPy"]),
                       ("Core", ["scikit-learn", "Data Visualization", "Machine Learning", "Data Analysis"]),
                       ("Advanced", ["Deep Learning", "PyTorch", "TensorFlow", "NLP", "Apache Spark"])],
    "DevOps Engineer": [("Foundations", ["Linux", "Git", "Bash/Shell", "Python"]),
                        ("Core", ["Docker", "CI/CD", "Jenkins", "Nginx", "AWS"]),
                        ("Advanced", ["Kubernetes", "Terraform", "Ansible", "Microservices"])],
    "Mobile Developer": [("Foundations", ["Git", "REST API", "Firebase"]),
                         ("Core", ["Flutter", "Dart", "React Native", "Kotlin"]),
                         ("Advanced", ["Android", "iOS", "Swift", "CI/CD"])],
    "UI/UX Designer": [("Foundations", ["Figma", "UI/UX Design", "Adobe XD"]),
                       ("Core", ["Adobe Photoshop", "Adobe Illustrator", "Webflow", "HTML", "CSS"]),
                       ("Advanced", ["Canva", "Google Analytics"])],
    "Digital Marketer": [("Foundations", ["SEO", "Google Analytics", "Microsoft Excel"]),
                         ("Core", ["Google Ads", "Facebook Ads", "WordPress", "HubSpot"]),
                         ("Advanced", ["Zapier", "Data Visualization", "Tableau"])],
}

# Only well-known official documentation / training pages. Anything not listed gets a category label, never a guessed URL.
ALLOWED_RESOURCE_HOSTS = ("docs.python.org", "flask.palletsprojects.com", "docs.docker.com", "developer.mozilla.org",
                          "scikit-learn.org", "pytorch.org", "aws.amazon.com")
OFFICIAL_RESOURCES = {
    "Python": ("Python official tutorial", "https://docs.python.org/3/tutorial/"),
    "Flask": ("Flask official documentation", "https://flask.palletsprojects.com/"),
    "Docker": ("Docker getting started", "https://docs.docker.com/get-started/"),
    "JavaScript": ("MDN JavaScript guide", "https://developer.mozilla.org/en-US/docs/Web/JavaScript"),
    "HTML": ("MDN HTML documentation", "https://developer.mozilla.org/en-US/docs/Web/HTML"),
    "CSS": ("MDN CSS documentation", "https://developer.mozilla.org/en-US/docs/Web/CSS"),
    "scikit-learn": ("scikit-learn user guide", "https://scikit-learn.org/stable/user_guide.html"),
    "Machine Learning": ("scikit-learn user guide", "https://scikit-learn.org/stable/user_guide.html"),
    "PyTorch": ("PyTorch tutorials", "https://pytorch.org/tutorials/"),
    "Deep Learning": ("PyTorch tutorials", "https://pytorch.org/tutorials/"),
    "AWS": ("AWS Training and Certification", "https://aws.amazon.com/training/"),
}
GENERIC_RESOURCE_CATEGORIES = [
    "Official documentation of the tool (search for its name + 'documentation')",
    "A guided beginner course (video or interactive) followed by exercises",
    "A small portfolio project that uses the skill end to end",
]


def resource_for(skill):
    """{skill, label, url|None, kind}: an allow-listed official link, or a clearly labelled category (no URL)."""
    entry = OFFICIAL_RESOURCES.get(skill)
    if entry and (urlparse(entry[1]).hostname or "") in ALLOWED_RESOURCE_HOSTS:
        return {"skill": skill, "label": entry[0], "url": entry[1], "kind": "official"}
    return {"skill": skill, "label": "Look for: " + GENERIC_RESOURCE_CATEGORIES[0], "url": None, "kind": "category"}


def career_interests():
    return list(CAREER_PATHS)


def roadmap(user_skills, interest, demand=None, max_per_stage=6):
    """
    Personalised roadmap: for each stage of the career path, the skills the freelancer lacks (ordered by real
    demand when demand figures exist), plus what they already have. Returns None for an unknown interest.
    """
    path = CAREER_PATHS.get(interest)
    if not path:
        return None
    have = canonical_map(user_skills)
    counts = {s["skill"].lower(): s["count"] for s in (demand or {}).get("skills", [])}
    stages, to_learn, known = [], [], []
    for name, skills in path:
        todo, done = [], []
        for skill in skills:
            (done if skill.lower() in have else todo).append(skill)
        todo.sort(key=lambda s: -counts.get(s.lower(), 0))
        todo = todo[:max_per_stage]
        stages.append({"stage": name, "learn": [{"skill": s, "demand": counts.get(s.lower()), "resource": resource_for(s)}
                                                 for s in todo], "have": done})
        to_learn += todo
        known += done
    total = sum(len(s) for _, s in path)
    return {"interest": interest, "stages": stages, "to_learn": to_learn, "known": known,
            "coverage_percent": round(len(known) / total * 100, 1) if total else 0.0,
            "note": "Career paths are a curated starting point, not a prediction. Order within a stage follows real demand "
                    "when posting data is available."}


# ---------------------------------------------------------------------------
# Job readiness
# ---------------------------------------------------------------------------
READINESS_WEIGHTS = {"target": 0.6, "market": 0.25, "profile": 0.15}
READINESS_FORMULA = ("readiness = 60% x target match + 25% x market coverage + 15% x profile completeness. "
                     "target match = matching required skills / required skills; market coverage = how many of the "
                     "top-15 most demanded skills you have; profile completeness = share of profile fields filled. "
                     "Parts that cannot be computed are left out and the other weights are re-scaled.")


def profile_completeness(profile):
    fields = ["professional_title", "bio", "skills", "experience_years", "hourly_rate", "location", "category"]
    filled = sum(1 for f in fields if (profile or {}).get(f) not in (None, "", [], 0))
    return round(filled / len(fields) * 100, 1)


def readiness(user_skills, gap, demand, profile=None):
    parts = []
    if gap and not gap.get("empty"):
        parts.append(("Target match", "target", gap["match_percent"]))
    top = [s["skill"] for s in (demand or {}).get("skills", [])[:15]]
    if top:
        have = canonical_map(user_skills)
        covered = sum(1 for s in top if s.lower() in have)
        parts.append(("Market coverage", "market", round(covered / len(top) * 100, 1)))
    if profile is not None:
        parts.append(("Profile completeness", "profile", profile_completeness(profile)))
    if not parts:
        return {"score": None, "parts": [], "formula": READINESS_FORMULA}
    total_w = sum(READINESS_WEIGHTS[k] for _, k, _ in parts)
    score = sum(READINESS_WEIGHTS[k] * v for _, k, v in parts) / total_w
    rows = [{"label": label, "value": v, "weight": round(READINESS_WEIGHTS[k] / total_w * 100)} for label, k, v in parts]
    level = "Strong" if score >= 75 else "Developing" if score >= 50 else "Early stage"
    return {"score": round(score), "level": level, "parts": rows, "formula": READINESS_FORMULA}


# ---------------------------------------------------------------------------
# Targets: platform project, api job, manual list
# ---------------------------------------------------------------------------
def resolve_target(kind, ref=None, manual=None):
    """-> {kind, title, skills, error}. Reads only; every id goes through to_oid."""
    db = get_db()
    if kind == "project":
        oid = to_oid(ref)
        doc = db.projects.find_one({"_id": oid}, {"title": 1, "required_skills": 1, "description": 1}) if oid else None
        if not doc:
            return {"kind": kind, "title": None, "skills": [], "error": "Project not found."}
        skills = doc.get("required_skills") or []
        if not skills:
            from ml.preprocessing import clean_text
            from ml.skill_extractor import extract_skills
            skills = extract_skills(clean_text(f"{doc.get('title', '')} . {doc.get('description', '')}"))
        return {"kind": kind, "title": doc.get("title"), "skills": list(skills), "error": None}
    if kind == "job":
        oid = to_oid(ref)
        doc = db.api_jobs.find_one({"_id": oid}, {"title": 1, "description": 1}) if oid else None   # read-only
        if not doc:
            return {"kind": kind, "title": None, "skills": [], "error": "Job not found."}
        processed = db.ml_processed_jobs.find_one({"source_id": oid}, {"extracted_skills": 1, "listed_skills": 1}) or {}
        skills = list(processed.get("listed_skills") or []) + list(processed.get("extracted_skills") or [])
        if not skills:
            from ml.preprocessing import clean_text
            from ml.skill_extractor import extract_skills
            skills = extract_skills(clean_text(f"{doc.get('title', '')} . {str(doc.get('description', ''))[:4000]}"))
        return {"kind": kind, "title": doc.get("title"), "skills": skills, "error": None}
    if kind == "manual":
        from utils.common import split_list
        skills = split_list(manual or "", max_items=MAX_SKILLS)
        return {"kind": kind, "title": "Manual skill list", "skills": skills,
                "error": None if skills else "Enter at least one skill."}
    return {"kind": kind, "title": None, "skills": [], "error": None}


def freelancer_skills(user_id):
    oid = to_oid(user_id)
    profile = get_db().freelancers.find_one({"user_id": oid}) if oid else None
    return list((profile or {}).get("skills") or []), profile


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def build_analysis(user_id, kind=None, ref=None, manual=None, interest=None):
    """Everything the dashboard shows, computed from the session user's own profile."""
    skills, profile = freelancer_skills(user_id)
    demand = demand_stats()
    target = resolve_target(kind, ref, manual) if kind else {"kind": None, "title": None, "skills": [], "error": None}
    gap = analyze_gap(skills, target["skills"]) if target["skills"] else None
    plan = roadmap(skills, interest, demand) if interest else None
    market_missing = [s["skill"] for s in demand["skills"] if s["skill"].lower() not in canonical_map(skills)][:10]
    ready = readiness(skills, gap, demand, profile)
    learn = (gap["missing"] if gap else []) or []
    return {"skills": skills, "target": target, "gap": gap, "demand": demand, "roadmap": plan,
            "market_missing": market_missing, "readiness": ready,
            "resources": [resource_for(s) for s in dict.fromkeys(learn + (plan["to_learn"][:6] if plan else []))][:12],
            "interest": interest}


def save_report(user_id, analysis):
    oid = to_oid(user_id)
    gap = analysis.get("gap") or {}
    doc = {"user_id": oid, "created_at": utcnow(),
           "target_kind": analysis["target"].get("kind"), "target_title": analysis["target"].get("title"),
           "user_skills": analysis.get("skills", []), "required_skills": analysis["target"].get("skills", []),
           "matching": gap.get("matching", []), "missing": gap.get("missing", []),
           "match_percent": gap.get("match_percent"), "interest": analysis.get("interest"),
           "roadmap": analysis.get("roadmap"), "readiness": (analysis.get("readiness") or {}).get("score"),
           "demand_source": analysis["demand"].get("source")}
    return get_db().skill_gap_reports.insert_one(doc).inserted_id


def list_reports(user_id, limit=50):
    oid = to_oid(user_id)
    return list(get_db().skill_gap_reports.find({"user_id": oid}).sort("created_at", -1).limit(limit)) if oid else []


def get_report(user_id, report_id):
    uid, rid = to_oid(user_id), to_oid(report_id)
    if not uid or not rid:
        return None
    return get_db().skill_gap_reports.find_one({"_id": rid, "user_id": uid})


def delete_report(user_id, report_id):
    uid, rid = to_oid(user_id), to_oid(report_id)
    if not uid or not rid:
        return False
    return get_db().skill_gap_reports.delete_one({"_id": rid, "user_id": uid}).deleted_count > 0
