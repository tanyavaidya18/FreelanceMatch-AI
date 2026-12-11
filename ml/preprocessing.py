"""
Text preprocessing for FreelanceMatch (Phase 7).

This module is PURE PYTHON: it never touches MongoDB, so every function can
be tested on sample strings and re-used by later ML phases (TF-IDF, etc.).

PIPELINE FOR ONE JOB POSTING
----------------------------
raw api_jobs document
   |
   |-- split_description()   -> separates the real job text ("body") from the
   |                            metadata trailer that the Upwork scrape glued
   |                            on the end ("Posted On: ... Category: ... Skills: ...")
   |-- parse_trailer()       -> reads the posting's OWN Category / Skills text
   |-- clean_text()          -> decode &amp;, remove HTML/URLs/emails, lowercase
   |-- tokenize()            -> split into words, drop stop words / numbers,
   |                            KEEP technical terms (c++, c#, node.js, .net ...)
   |-- extract_skills()      -> dictionary-based skills from title + body
   '-- build record          -> dict ready to store in ml_processed_jobs

DESIGN DECISIONS (explained simply)
-----------------------------------
* Stemming / lemmatization is NOT applied. Stemmers damage technical words
  (e.g. "pandas" -> "panda", "kubernetes" -> "kubernet") and they would
  need an extra package (NLTK). TF-IDF works well on plain tokens, and we
  have no evaluation yet that proves stemming would help. Can be revisited
  in the ML evaluation phase.
* Stop words come from a small built-in list (no extra package needed).
* "skills" and "category" are NOT CSV columns. We only use text that is
  really present: (a) dictionary skills found in the title/body, and
  (b) the Category / Skills text that the posting itself contains.
  They are stored under separate field names so nothing is mixed up.
"""

import hashlib
import html
import math
import re
import unicodedata
from collections import namedtuple
from datetime import datetime, timezone

from ml.skill_extractor import extract_skills

PREPROCESSING_VERSION = "1.0"

# A record needs at least this many meaningful tokens (title + body) to be
# useful for TF-IDF. Anything shorter is treated as "unusable".
MIN_TOKENS = 3

# ---------------------------------------------------------------------------
# Stop words (standard English function words). Technical terms such as
# "go", "r", "c" are NOT in this list on purpose.
# ---------------------------------------------------------------------------
STOP_WORDS = frozenset("""
a about above after again against all also am an and any are aren as at be because
been before being below between both but by can cannot could couldn did didn do does
doesn doing don down during each etc few for from further had hadn has hasn have
haven having he her here hers herself him himself his how i if in into is isn it its
itself just ll me more most mustn my myself no nor not now of off on once only or
other our ours ourselves out over own re same shan she should shouldn so some such
than that the their theirs them themselves then there these they this those through
to too under until up ve very was wasn we were weren what when where which while who
whom why will with won would wouldn you your yours yourself yourselves
e.g i.e via per within without will shall may might must get got
""".split())

# ---------------------------------------------------------------------------
# Regular expressions (compiled once)
# ---------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_INVISIBLE_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_SPACE_RE = re.compile(r"\s+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})

# The scrape often glues sentences together ("leads.We'll"). Insert a space
# after . ! ? when a lowercase letter/digit is followed by Capital+lowercase.
# The look-aheads protect "Node.Js" / "ASP.Net" style names.
_GLUED_SENTENCE_RE = re.compile(r"(?<=[a-z0-9])([.!?])(?=[A-Z][a-z])(?![Jj][Ss]\b)(?![Nn]et\b)")

# Token = word that may contain inner "." or "-" (node.js, front-end, asp.net)
# and may end with + / ++ / # (c++, c#). ".net" is handled as a special case.
_TOKEN_RE = re.compile(r"\.net\b|[a-z0-9]+(?:[.\-][a-z0-9]+)*(?:\+\+|\+|#)?")

# --- metadata trailer ------------------------------------------------------
# Real format (verified on the dataset), everything glued with no spaces:
#   <job text>[Budget: $500 | Hourly Range: $10.00-$50.00 (or a single $4.00)]Posted On: <date>
#   Category: <cat>Skills:<a, b, c>Skills:<a, b, c>Country: <x>click to apply
_TRAILER_START_RE = re.compile(
    r"(?:Budget:\s*\$?[\d,.]+\s*|Hourly Range:\s*\$?[\d,.]+(?:\s*-\s*\$?[\d,.]+)?\s*)?Posted On:"
)
_CATEGORY_RE = re.compile(r"Category:\s*(.*?)\s*(?=Skills:|Country:|click to apply|$)", re.S)
_SKILLS_RE = re.compile(r"Skills:\s*(.*?)\s*(?=Skills:|Country:|click to apply|$)", re.S)
_CLICK_TO_APPLY_RE = re.compile(r"click to apply\s*$", re.IGNORECASE)

PreprocessResult = namedtuple("PreprocessResult", ["status", "record", "dedupe_key"])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _as_text(value):
    """Turn None / NaN / numbers into a safe string ('' for missing)."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value if isinstance(value, str) else str(value)


def _as_number(value):
    """Return a plain Python float, or None for missing / NaN / non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _as_job_type(value):
    """is_hourly True -> 'HOURLY', False -> 'FIXED', missing -> None (not guessed)."""
    if value is True:
        return "HOURLY"
    if value is False:
        return "FIXED"
    return None


def _as_datetime(value):
    """Parse '2024-02-17 09:09:54+00:00' (or a datetime) -> aware datetime, else None."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = _as_text(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_text(value):
    """
    Clean one text field:
      decode HTML entities (&amp; -> &), strip HTML tags, URLs and e-mails,
      fix glued sentences, normalise unicode/quotes, lowercase, squeeze spaces.
    Punctuation is KEPT here (so c++, node.js stay readable); tokenize()
    decides what to drop later. Returns '' for missing values.
    """
    text = _as_text(value)
    if not text:
        return ""

    for _ in range(2):                       # handles double-encoded "&amp;amp;"
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped

    text = unicodedata.normalize("NFKC", text)   # also turns \xa0 into a space
    text = text.translate(_QUOTES)
    text = _INVISIBLE_RE.sub("", text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _GLUED_SENTENCE_RE.sub(r"\1 ", text)
    text = text.lower()
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text):
    """
    Split CLEANED text into tokens.
    Drops: stop words, pure numbers ("500", "5+"), single letters.
    Keeps: c++, c#, node.js, .net, asp.net, front-end, web3, 3d ...
    """
    tokens = []
    for token in _TOKEN_RE.findall(text or ""):
        core = token.rstrip("+#")
        if core.isdigit():
            continue
        if len(core) < 2 and not token.endswith(("+", "#")):
            continue
        if token in STOP_WORDS:
            continue
        tokens.append(token)
    return tokens


# ---------------------------------------------------------------------------
# Splitting the metadata trailer from the job text
# ---------------------------------------------------------------------------
def split_description(raw_description):
    """
    Return (body, trailer) from a raw api_jobs description.
    body    = the actual job text written by the client
    trailer = "Posted On: ... Category: ... Skills: ... Country: ..." (or '')
    If the trailer marker is not found, the whole text is treated as body.
    """
    raw = _as_text(raw_description)
    match = _TRAILER_START_RE.search(raw)
    if match:
        return raw[:match.start()], raw[match.start():]
    return _CLICK_TO_APPLY_RE.sub("", raw), ""


def parse_trailer(trailer):
    """
    Read the posting's OWN Category and Skills text from the trailer.
    Returns (category or None, listed_skills list). Nothing is invented: if a
    label is missing, the result is None / [].
    """
    if not trailer:
        return None, []

    category = None
    match = _CATEGORY_RE.search(trailer)
    if match:
        value = _SPACE_RE.sub(" ", match.group(1)).strip()
        category = value or None

    listed = []
    match = _SKILLS_RE.search(trailer)          # first block only (it is repeated)
    if match:
        seen = set()
        for item in match.group(1).split(","):
            skill = _SPACE_RE.sub(" ", item).strip()
            if skill and len(skill) <= 80 and skill.casefold() not in seen:
                seen.add(skill.casefold())
                listed.append(skill)
    return category, listed


# ---------------------------------------------------------------------------
# Duplicate detection key
# ---------------------------------------------------------------------------
def make_dedupe_key(title_tokens, body_tokens):
    """
    Two postings are duplicates when their title AND description text are the
    same after cleaning (case, punctuation, spacing and the metadata trailer
    - which contains the posting timestamp - are ignored).
    Title alone is NOT used: the dataset has thousands of different jobs that
    simply share a title such as "Data Entry".
    """
    joined = " ".join(title_tokens) + "|" + " ".join(body_tokens)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Main entry point: one api_jobs document -> one processed record
# ---------------------------------------------------------------------------
def preprocess_job(doc):
    """
    Process one api_jobs document (a dict). Returns PreprocessResult:
      status     'ok' | 'empty' | 'too_short'
      record     dict for ml_processed_jobs (None unless status == 'ok')
      dedupe_key sha1 string used by the pipeline to spot duplicates

    Missing title/description are handled: they become '' and the record is
    judged on whatever real text remains.
    """
    title_raw = _as_text(doc.get("title"))
    body_raw, trailer_raw = split_description(doc.get("description"))

    title = clean_text(title_raw)
    body = clean_text(body_raw)

    if not title and not body:
        return PreprocessResult("empty", None, None)

    title_tokens = tokenize(title)
    body_tokens = tokenize(body)
    tokens = title_tokens + body_tokens
    if len(tokens) < MIN_TOKENS:
        return PreprocessResult("too_short", None, None)

    category, listed_skills = parse_trailer(trailer_raw)
    extracted = extract_skills(f"{title} . {body}")

    record = {
        "source_id": doc.get("_id"),
        "external_id": doc.get("external_id"),
        "source_url": doc.get("source_url"),
        "title": title,
        "cleaned_description": body,
        "processed_text": " ".join(tokens),
        "token_count": len(tokens),
        "extracted_skills": extracted,
        "skill_count": len(extracted),
        "listed_skills": listed_skills,
        "category": category,
        "category_source": "posting_text" if category else None,
        "country": (_as_text(doc.get("location") or doc.get("country")).strip() or None),
        "job_type": _as_job_type(doc.get("is_hourly")),
        "budget": _as_number(doc.get("budget")),
        "hourly_low": _as_number(doc.get("hourly_low")),
        "hourly_high": _as_number(doc.get("hourly_high")),
        "published_date": _as_datetime(doc.get("published_date")),
        "preprocessing_version": PREPROCESSING_VERSION,
    }
    return PreprocessResult("ok", record, make_dedupe_key(title_tokens, body_tokens))
