"""
Resume text extraction and information extraction (Phase 15).

  extract_text(data, extension)   PDF -> PyMuPDF, DOCX -> python-docx (paragraphs + tables). Returns plain text.
  parse_resume(text)              rule-based extraction: contact details, skills, education, experience (years +
                                  entries), certifications, projects, detected sections.
  completeness(parsed)            transparent 100-point score with a per-part breakdown and tips.

Skills come from the project's own skill dictionary (ml/skill_extractor), the same one used for job postings, so
resume skills and job skills are directly comparable. spaCy is OPTIONAL: when `spacy` and `en_core_web_sm` are
installed, organisation names are used as extra hints for experience entries; otherwise the parser works unchanged.

Nothing here invents information: every extracted item is text that is actually in the resume, and the user reviews
it before anything is copied into their profile.
"""

import io
import logging
import re
from datetime import datetime

from ml.preprocessing import clean_text
from ml.skill_extractor import extract_skills

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 60000

SECTION_ALIASES = {
    "skills": ("skills", "technical skills", "key skills", "core competencies", "technologies", "tech stack", "skill set"),
    "education": ("education", "academic background", "academics", "qualifications", "education and training"),
    "experience": ("experience", "work experience", "professional experience", "employment history",
                   "work history", "internships", "internship experience", "employment"),
    "certifications": ("certifications", "certification", "licenses", "licences", "courses", "certificates",
                       "licenses and certifications", "training"),
    "projects": ("projects", "personal projects", "academic projects", "key projects", "selected projects"),
    "summary": ("summary", "profile", "objective", "career objective", "about me", "professional summary"),
}
_HEADING_LOOKUP = {alias: key for key, aliases in SECTION_ALIASES.items() for alias in aliases}

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,5}[\s-]?\d{3,5}(?!\d)")
_LINKEDIN = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/[A-Za-z0-9_/%.-]+", re.I)
_GITHUB = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", re.I)
_DEGREE = re.compile(r"\b(b\.?\s?tech|m\.?\s?tech|b\.?\s?e\b|m\.?\s?e\b|b\.?\s?sc|m\.?\s?sc|bca|mca|b\.?\s?a\b|m\.?\s?a\b|mba|"
                     r"ph\.?\s?d|bachelor[’']?s?|master[’']?s?|diploma|associate degree|b\.?\s?com|m\.?\s?com|high school|"
                     r"secondary school|10\+2|hsc|ssc|doctorate)\b", re.I)
_CERT_WORDS = re.compile(r"\b(certified|certificate|certification|aws|azure|gcp|google cloud|coursera|udemy|edx|nptel|"
                         r"scrum|pmp|cka|ckad|oracle|cisco|comptia|license|licence)\b", re.I)
_YEAR_RANGE = re.compile(r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
                         r"(?:((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})|(present|current|now|ongoing))", re.I)
_YEARS_CLAIM = re.compile(r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?\s+(?:professional\s+|work\s+|industry\s+)?experience", re.I)
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


class ResumeError(Exception):
    """`message` is safe to show to the user."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_text(data, extension):
    extension = (extension or "").lower().lstrip(".")
    try:
        if extension == "pdf":
            text = _pdf_text(data)
        elif extension == "docx":
            text = _docx_text(data)
        else:
            raise ResumeError("Only PDF and DOCX resumes are supported.")
    except ResumeError:
        raise
    except Exception:
        logger.exception("Resume text extraction failed")
        raise ResumeError("We could not read this file. It may be damaged or password-protected.")
    text = re.sub(r"[ \t]+", " ", text.replace("\x00", ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 30:
        raise ResumeError("No readable text was found. Scanned/image-only resumes are not supported (OCR is not enabled); "
                          "please upload a text-based PDF or a DOCX.")
    return text[:MAX_TEXT_CHARS]


def _pdf_text(data):
    try:
        import pymupdf as fitz
    except ImportError:                                  # older PyMuPDF
        import fitz
    parts = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ResumeError("This PDF is password-protected.")
        for index, page in enumerate(doc):
            if index >= 15:                              # a resume longer than 15 pages is not a resume
                break
            parts.append(page.get_text("text"))
    return "\n".join(parts)


def _docx_text(data):
    import docx
    document = docx.Document(io.BytesIO(data))
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                if cell.text not in cells:
                    cells.append(cell.text)
            lines.append(" | ".join(c.strip() for c in cells if c.strip()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------
def split_sections(text):
    """{'header': [...], 'skills': [...], ...}: lines grouped under the heading they follow."""
    sections = {"header": []}
    current = "header"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        key = _HEADING_LOOKUP.get(re.sub(r"[^a-z& ]", "", line.lower()).replace("&", "and").strip())
        if key and len(line) <= 40:
            current = key
            sections.setdefault(current, [])
            continue
        # "Skills: Python, Flask" on one line
        head, sep, rest = line.partition(":")
        key = _HEADING_LOOKUP.get(head.strip().lower()) if sep else None
        if key and rest.strip():
            current = key
            sections.setdefault(current, []).append(rest.strip())
            continue
        sections.setdefault(current, []).append(line)
    return sections


# ---------------------------------------------------------------------------
# Optional spaCy
# ---------------------------------------------------------------------------
_NLP = {"loaded": False, "nlp": None}


def spacy_available():
    return _load_spacy() is not None


def _load_spacy():
    if not _NLP["loaded"]:
        _NLP["loaded"] = True
        try:
            import spacy
            _NLP["nlp"] = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception:                                # not installed / model missing: perfectly fine
            _NLP["nlp"] = None
    return _NLP["nlp"]


def spacy_organisations(text, limit=10):
    nlp = _load_spacy()
    if nlp is None:
        return []
    try:
        doc = nlp(text[:8000])
        seen, orgs = set(), []
        for ent in doc.ents:
            if ent.label_ == "ORG" and ent.text.lower() not in seen and len(ent.text) < 60:
                seen.add(ent.text.lower())
                orgs.append(ent.text.strip())
        return orgs[:limit]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------
def _contact(text):
    email = _EMAIL.search(text)
    phone = None
    for match in _PHONE.finditer(text[:3000]):
        digits = re.sub(r"\D", "", match.group(0))
        if 9 <= len(digits) <= 13:
            phone = match.group(0).strip()
            break
    linkedin, github = _LINKEDIN.search(text), _GITHUB.search(text)
    return {"email": email.group(0) if email else None, "phone": phone,
            "linkedin": linkedin.group(0) if linkedin else None, "github": github.group(0) if github else None}


def _bullets(lines, limit):
    items = []
    for line in lines:
        item = re.sub(r"^[\-•●▪\*·>]+\s*", "", line).strip()
        if len(item) >= 3:
            items.append(item[:300])
        if len(items) >= limit:
            break
    return items


def _education(sections, text):
    lines = sections.get("education") or [l for l in text.splitlines() if _DEGREE.search(l)]
    entries = [l for l in _bullets(lines, 12) if _DEGREE.search(l) or re.search(r"universit|college|institute|school", l, re.I)]
    return entries[:6] or _bullets(sections.get("education", []), 4)


def _years_from_ranges(text, now=None):
    now = now or datetime.utcnow()
    spans = []
    for m in _YEAR_RANGE.finditer(text):
        start = int(m.group(2)) + (_MONTHS.get((m.group(1) or "jan")[:3].lower(), 1) - 1) / 12
        if m.group(5):
            end = now.year + (now.month - 1) / 12
        else:
            end = int(m.group(4)) + (_MONTHS.get((m.group(3) or "dec")[:3].lower(), 12) - 1) / 12
        if 0 <= end - start <= 40 and start <= now.year + 1:
            spans.append((start, end))
    spans.sort()
    total, last_end = 0.0, None
    for start, end in spans:                              # merge overlaps so parallel jobs are not double counted
        if last_end is None or start > last_end:
            total += end - start
            last_end = end
        elif end > last_end:
            total += end - last_end
            last_end = end
    return round(total, 1)


def _experience(sections, text):
    lines = sections.get("experience", [])
    claim = _YEARS_CLAIM.search(text)
    claimed = float(claim.group(1)) if claim else None
    from_ranges = _years_from_ranges("\n".join(lines) if lines else text) if (lines or text) else 0.0
    entries = [l for l in _bullets(lines, 30) if _YEAR_RANGE.search(l) or re.search(r"\b(developer|engineer|intern|analyst|designer|manager|consultant|freelanc|lead|architect)\b", l, re.I)][:8]
    years = from_ranges if from_ranges else (claimed or 0.0)
    return {"years": years, "years_source": "date ranges" if from_ranges else ("stated in the resume" if claimed else None),
            "claimed_years": claimed, "entries": entries, "organisations": spacy_organisations("\n".join(lines))}


def _certifications(sections, text):
    lines = sections.get("certifications")
    if lines:
        return _bullets(lines, 10)
    return [l for l in _bullets(text.splitlines(), 400) if re.search(r"\bcertified\b|\bcertification\b|\bcertificate\b", l, re.I)][:6]


def _projects(sections):
    items = []
    for line in sections.get("projects", []):
        stripped = re.sub(r"^[\-•●▪\*·>]+\s*", "", line).strip()
        is_bullet = stripped != line.strip()
        if not is_bullet and 3 <= len(stripped) <= 120:   # a short non-bullet line is usually a project title
            items.append(stripped)
        elif not items and stripped:
            items.append(stripped[:120])
        if len(items) >= 8:
            break
    return items


def parse_resume(text):
    sections = split_sections(text)
    skills_text = " . ".join(sections.get("skills", [])) if sections.get("skills") else ""
    listed = extract_skills(clean_text(skills_text)) if skills_text else []
    everywhere = extract_skills(clean_text(text))
    skills = sorted(set(listed) | set(everywhere))
    summary = " ".join(sections.get("summary", []))[:600]
    name_guess = next((l for l in sections.get("header", []) if 2 <= len(l.split()) <= 4 and not re.search(r"[@\d]", l)), None)
    parsed = {
        "name_guess": name_guess,
        "contact": _contact(text),
        "summary": summary,
        "skills": skills,
        "skills_in_skills_section": sorted(listed),
        "education": _education(sections, text),
        "experience": _experience(sections, text),
        "certifications": _certifications(sections, text),
        "projects": _projects(sections),
        "sections_found": sorted(k for k, v in sections.items() if k != "header" and v),
        "word_count": len(text.split()),
        "spacy_used": spacy_available(),
    }
    return parsed


# ---------------------------------------------------------------------------
# Completeness score (100 points, fully transparent)
# ---------------------------------------------------------------------------
def completeness(parsed):
    contact = parsed.get("contact") or {}
    exp = parsed.get("experience") or {}
    rows = []

    def add(label, got, maximum, tip):
        rows.append({"label": label, "points": round(got, 1), "max": maximum, "tip": None if got >= maximum else tip})

    pts = (6 if contact.get("email") else 0) + (4 if contact.get("phone") else 0) + (3 if contact.get("linkedin") else 0) + (2 if contact.get("github") else 0)
    add("Contact details", pts, 15, "Add email (6), phone (4), LinkedIn (3) and GitHub (2) links.")
    add("Skills", min(len(parsed.get("skills", [])), 8) / 8 * 25, 25, "List at least 8 relevant technical skills (25 points scale with the count, up to 8).")
    add("Education", 15 if parsed.get("education") else 0, 15, "Add an Education section with your degree and institution.")
    has_exp = bool(exp.get("entries")) or (exp.get("years") or 0) > 0
    add("Work experience", 20 if has_exp else 0, 20, "Add an Experience section with roles and date ranges (e.g. Jan 2022 - Present).")
    add("Projects", min(len(parsed.get("projects", [])), 2) / 2 * 15, 15, "Describe at least 2 projects with the technologies you used.")
    add("Certifications", 10 if parsed.get("certifications") else 0, 10, "Add relevant certifications or courses, if you have any.")
    score = round(sum(r["points"] for r in rows))
    return {"score": score, "breakdown": rows, "tips": [r["tip"] for r in rows if r["tip"]]}
