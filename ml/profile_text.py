"""
Freelancer profile -> searchable text (Phase 8, preparation only).

Turns a document from the `freelancers` collection into text in EXACTLY the same
format as Phase 7's `processed_text` (lower-case, cleaned, stop words removed,
technical terms such as "c++" and "node.js" kept). Using the same cleaning
code for jobs and profiles matters: TF-IDF can only match words that are
written the same way on both sides.

FIELDS USED  (checked against the real schema from Phases 3-4)
-------------------------------------------------------------
professional_title  str          -> text
category            str          -> text
skills              list[str]    -> text
bio                 str          -> text
portfolio           list[str]    -> text ONLY if an item contains real words.
                                    Today portfolio items are bare URLs, which the
                                    cleaning step removes, so they add nothing.
                                    (There is no "portfolio description" field in
                                    the schema, so none is invented.)
experience_years    number       -> NOT put into the text. It is a number, and
                                    numbers are meaningless to TF-IDF. It is
                                    returned separately by profile_text_parts()
                                    for the later recommendation phase.

Not used on purpose: hourly_rate, location, availability, rating (they are
structured filters/scores, not text), and user_id / created_at (identifiers).

This module is pure Python: no MongoDB, no scikit-learn.
This is NOT the recommendation engine - it only prepares text for it.
"""

from ml.preprocessing import clean_text, tokenize

TEXT_FIELDS = ("professional_title", "category", "skills", "bio", "portfolio")


def _to_list(value):
    """Skills/portfolio should be lists; be forgiving if a string or None arrives."""
    if value is None:
        return []
    if isinstance(value, str):
        return [part for part in value.split(",")]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return []


def _tokens(value):
    """cleaned + tokenised words of one text value ([] for missing/non-text)."""
    if isinstance(value, dict):                        # future-proof: {"title":..., "description":...}
        return [t for key in ("title", "description") for t in _tokens(value.get(key))]
    if not isinstance(value, str):
        return []
    return tokenize(clean_text(value))


def profile_text_parts(profile):
    """
    Break a freelancer profile into its usable pieces.
    Returns a dict:
        text              the combined, processed text (may be '')
        skills            cleaned skill phrases as the freelancer wrote them
        experience_years  float >= 0, or None if missing/invalid
        has_text          True if the profile has anything to match on
    Missing fields are simply skipped - nothing is made up.
    """
    profile = profile or {}
    tokens = []

    tokens += _tokens(profile.get("professional_title"))
    tokens += _tokens(profile.get("category"))

    skills_clean = []
    for skill in _to_list(profile.get("skills")):
        skill_tokens = _tokens(skill)
        if skill_tokens:
            skills_clean.append(" ".join(skill_tokens))
            tokens += skill_tokens

    tokens += _tokens(profile.get("bio"))
    for item in _to_list(profile.get("portfolio")):
        tokens += _tokens(item)

    experience = profile.get("experience_years")
    try:
        experience = float(experience)
        experience = experience if experience >= 0 else None
    except (TypeError, ValueError):
        experience = None
    if experience != experience:        # NaN check
        experience = None

    text = " ".join(tokens)
    return {
        "text": text,
        "skills": skills_clean,
        "experience_years": experience,
        "has_text": bool(text),
    }


def prepare_profile_text(profile):
    """Convenience: just the processed text for a freelancer profile ('' if empty)."""
    return profile_text_parts(profile)["text"]
