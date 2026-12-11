"""
Explainable AI (Phase 11): WHY was this freelancer / project recommended?

WHAT IT DOES
------------
Turns one recommendation (as produced by the Phase 9 or Phase 10 engine) into a structured
explanation with three layers:

  1. AT A GLANCE   an overall percentage, a plain label, and short lists of strengths, gaps and
                   "not compared" factors.
  (The overall label is shown with how much evidence stands behind it: "based on 2 of 5 factors".)
  2. SCORE BREAKDOWN  one row per factor (skills, text similarity, experience, budget and, for
                   freelancer->project, category): its own 0-100 % score, its weight, and the
                   POINTS it adds to the overall score. The points add up to the overall score.
  3. EVIDENCE      for each factor the real facts behind it: which skills matched / were missing,
                   the cosine similarity and the words that drive it, years vs the level asked,
                   rate vs budget, the two categories.

HOW IT STAYS HONEST (the important part)
----------------------------------------
* NO SECOND FORMULA. The breakdown feeds the recommendation's own component scores through the
  engine's real `rs.combine_scores` with the engine's real WEIGHTS - the same function the
  engine used - and then CHECKS the result against the recommendation's stored `match_score`
  (`verify_explanation`). If they ever disagree the breakdown is not shown (`show_breakdown`
  is False) and a warning is logged, rather than showing numbers that do not add up.
* NOTHING IS INVENTED. Every sentence is built from fields that exist in the recommendation or
  its project / profile: skill names come from the matching/missing lists, numbers from the
  scores, words from the TF-IDF overlap. There are no ratings, reviews or assumed values.
* MISSING DATA IS STATED, NOT HIDDEN. A factor that could not be computed is listed as "not
  compared" with the specific reason (e.g. "the project budget is a fixed price, which cannot be
  compared with an hourly rate"), and the weights of the remaining factors are shown re-scaled.

The overall label (Strong / Good / Moderate / Weak) only describes the SCORE (>= 80 / 60 / 40 %).
It is a presentation aid: the scores are not yet evaluated against real hiring outcomes.

PRIVACY: the explanation only uses data already shown on the recommendation cards (public
profile fields, project fields). Nothing is read from or written to the database here.
"""

import logging
import math

import services.freelancer_recommendation_service as fs
import services.recommendation_service as rs

logger = logging.getLogger(__name__)

CLIENT_TO_FREELANCER = "client_to_freelancer"
FREELANCER_TO_PROJECT = "freelancer_to_project"

LABELS = {"skills": "Skills", "text": "Text similarity", "experience": "Experience",
          "budget": "Budget", "category": "Category"}
ORDER = {CLIENT_TO_FREELANCER: ("skills", "text", "experience", "budget"),
         FREELANCER_TO_PROJECT: ("skills", "text", "experience", "budget", "category")}

TOLERANCE = 1e-4            # match_score is stored rounded to 4 decimals
POINTS_TOLERANCE = 0.1      # displayed points are rounded to 0.1

# Wording for each direction (the page speaks TO a freelancer, ABOUT a freelancer for a client).
_WORDS = {
    CLIENT_TO_FREELANCER: {"subj": "This freelancer", "poss": "their", "Poss": "This freelancer's",
                           "lists": "lists", "has": "has", "mentions": "mentions",
                           "profile": "The freelancer's profile text"},
    FREELANCER_TO_PROJECT: {"subj": "You", "poss": "your", "Poss": "Your",
                            "lists": "list", "has": "have", "mentions": "mention",
                            "profile": "Your profile text"},
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def score_label(percent):
    """Plain-language label for an overall percentage (describes the score only)."""
    if percent >= 80:
        return "Strong match"
    if percent >= 60:
        return "Good match"
    if percent >= 40:
        return "Moderate match"
    return "Weak match"


def _largest_remainder(values, decimals=1):
    """
    Round {name: float} to `decimals` places so the ROUNDED values add up exactly to the rounded
    total (plain rounding can be off by 0.1 when several values are shown next to their sum).
    """
    scale = 10 ** decimals
    scaled = {k: v * scale for k, v in values.items()}
    floors = {k: int(math.floor(v + 1e-9)) for k, v in scaled.items()}
    leftover = int(round(sum(scaled.values()))) - sum(floors.values())
    for key in sorted(scaled, key=lambda k: scaled[k] - floors[k], reverse=True)[:max(leftover, 0)]:
        floors[key] += 1
    return {k: floors[k] / scale for k in floors}


def _percent(score):
    return None if score is None else round(score * 100)


def _names(items, limit=4):
    items = list(items)
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f" and {len(items) - limit} more"


def _status_for_ratio(score):
    if score is None:
        return "unavailable"
    if score >= 0.999:
        return "strong"
    if score >= 0.5:
        return "partial"
    return "weak"


# ---------------------------------------------------------------------------
# One builder per factor. Each returns {"summary", "status", "facts", "strength", "gap", "reason"}
# (+ tags). `ctx` describes the situation: direction, wording, and the facts about both sides.
# ---------------------------------------------------------------------------
def _skills_factor(rec, ctx):
    w, noun = ctx["words"], ctx["noun"]
    matching, missing = list(rec.get("matching_skills") or []), list(rec.get("missing_skills") or [])
    total, score = len(matching) + len(missing), rec.get("skill_score")
    if rec.get("required_source") == "required_skills" or (rec.get("required_source") is None and ctx["is_job"]):
        where = "skills the posting lists" if ctx["is_job"] else "required skills"
    else:
        where = f"skills mentioned in the {noun} description"
    facts = {"matching": matching, "missing": missing, "required_total": total, "matched_count": len(matching),
             "required_source": rec.get("required_source"), "profile_skills_source": rec.get("skills_source")}
    out = {"facts": facts, "matching": matching, "missing": missing, "strength": None, "gap": None, "reason": None}

    if score is None:
        if total == 0:
            out["reason"] = f"The {noun} lists no required skills and none could be detected in its description."
        else:
            out["reason"] = f"{w['subj']} {w['lists']} no skills and {w['mentions']} none in {w['poss']} profile text."
        out["summary"] = out["reason"] + " Skills were not compared."
        out["status"] = "unavailable"
        return out

    if matching:
        text = f"{w['subj']} {w['lists']} {len(matching)} of the {total} {where}: {', '.join(matching)}."
        if missing:
            text += f" Not listed: {', '.join(missing)}."
        if rec.get("skills_source") == "profile_text":
            text += f" These were found in {w['poss']} profile text rather than in a skills list."
        out["strength"] = (f"All {total} {where} matched" if not missing else f"{len(matching)} of {total} {where} matched")
    else:
        text = f"None of the {total} {where} appear in {w['poss']} skills."
    if missing:
        out["gap"] = f"Missing: {_names(missing)}"
    out["summary"] = text
    out["status"] = _status_for_ratio(score) if matching else "weak"
    return out


def _text_factor(rec, ctx):
    w, noun = ctx["words"], ctx["noun"]
    similarity = rec.get("text_similarity")
    terms = list(rec.get("shared_terms") or [])
    out = {"facts": {"cosine_similarity": similarity, "full_match_at": rs.TEXT_SIM_FULL, "shared_terms": terms},
           "shared_terms": terms, "strength": None, "gap": None, "reason": None}
    if similarity is None:
        if not ctx["text_model_used"]:
            out["reason"] = "The TF-IDF text model has not been trained, so wording was not compared."
        else:
            out["reason"] = "Either text was empty or none of its words are known to the text model."
        out["summary"] = out["reason"]
        out["status"] = "unavailable"
        return out

    score = rs._text_result(similarity)["score"]
    if similarity >= 0.30:
        word, out["status"] = "closely similar", "strong"
        out["strength"] = "Profile wording closely matches the description"
    elif similarity >= rs.MIN_TEXT_SIM:
        word, out["status"] = "somewhat similar", "partial"
        out["strength"] = "Profile wording somewhat matches the description"
    else:
        word, out["status"] = "only slightly similar", "weak"
        out["gap"] = "Little wording in common with the description"
    text = (f"{w['profile']} is {word} to the {noun} description (cosine similarity {similarity:.2f}). "
            f"A similarity of {rs.TEXT_SIM_FULL:g} or more counts as a full match, so this factor scores {score * 100:.0f}%.")
    if terms:
        text += " Words that drive the match: " + ", ".join(f"{t['term']} ({t['share'] * 100:.0f}%)" for t in terms) + "."
    out["summary"] = text
    return out


def _experience_factor(rec, ctx):
    w, noun = ctx["words"], ctx["noun"]
    level, years, score = ctx["item"]["experience_level"], ctx["person"]["experience_years"], rec.get("experience_score")
    out = {"facts": {"years": years, "level": level}, "strength": None, "gap": None, "reason": None}
    if score is None:
        if not level:
            out["reason"] = ("Upwork postings in the dataset do not state an experience level." if ctx["is_job"]
                             else f"The {noun} does not state an experience level.")
        else:
            out["reason"] = (f"{w['subj']} {w['has']} not entered any years of experience "
                             "(a value of 0 is treated as 'not provided').")
        out["summary"] = out["reason"] + " Experience was not compared."
        out["status"] = "unavailable"
        return out

    minimum = rs.EXPERIENCE_MIN_YEARS[str(level).upper()]
    asks = f"{str(level).lower()} level" + (f" (about {rs._fmt_number(minimum)}+ years)" if minimum else " (any experience meets it)")
    out["facts"]["required_years"] = minimum
    text = f"{w['subj']} {w['has']} {rs._fmt_years(years)} of experience; the {noun} asks for {asks}."
    if score >= 0.999:
        text += " This meets the request."
        out["strength"], out["status"] = "Experience meets the requested level", "strong"
    else:
        text += f" That is {score * 100:.0f}% of the requested years."
        out["gap"] = f"Experience is below the requested level ({rs._fmt_years(years)} of about {rs._fmt_number(minimum)})"
        out["status"] = _status_for_ratio(score)
    out["summary"] = text
    return out


def _budget_factor(rec, ctx):
    w, noun = ctx["words"], ctx["noun"]
    kind, budget, rate = ctx["item"]["budget_type"], ctx["item"]["budget"], ctx["person"]["hourly_rate"]
    score = rec.get("budget_score")
    out = {"facts": {"budget_type": kind, "budget": budget, "hourly_rate": rate}, "strength": None, "gap": None, "reason": None}
    if score is None:
        if kind == "FIXED":
            amount = f" (${rs._fmt_number(budget)})" if budget else ""
            out["reason"] = f"The {noun}'s budget is a fixed price{amount}; a total price cannot be compared with an hourly rate."
        elif kind != "HOURLY":
            out["reason"] = f"The {noun} does not say whether its budget is hourly or fixed."
        elif budget is None:
            out["reason"] = f"The {noun} states no hourly budget."
        else:
            out["reason"] = f"{w['subj']} {w['has']} not entered an hourly rate."
        out["summary"] = out["reason"] + " Budget was not compared."
        out["status"] = "unavailable"
        return out

    limit = (f"{noun}'s hourly range (up to ${rs._fmt_number(budget)}/h)" if ctx["is_job"]
             else f"{noun}'s hourly budget of ${rs._fmt_number(budget)}/h")
    if rate <= budget:
        out["summary"] = f"{w['Poss']} hourly rate of ${rs._fmt_number(rate)}/h is within the {limit}."
        out["strength"], out["status"] = "Rate is within the hourly budget", "strong"
    else:
        over = round((rate / budget - 1) * 100)
        out["summary"] = (f"{w['Poss']} hourly rate of ${rs._fmt_number(rate)}/h is {over}% above the {limit}, "
                          f"so this factor scores {score * 100:.0f}%.")
        out["gap"] = f"Rate is {over}% above the hourly budget"
        out["status"] = _status_for_ratio(score)
    return out


def _category_factor(rec, ctx):
    noun = ctx["noun"]
    mine, theirs, score = ctx["person"]["category"], ctx["item"]["category"], rec.get("category_score")
    out = {"facts": {"your_category": mine, "item_category": theirs}, "strength": None, "gap": None, "reason": None}
    if score is None:
        out["reason"] = f"The {noun} has no category." if not theirs else "You have not set a category on your profile."
        out["summary"] = out["reason"] + " Category was not compared."
        out["status"] = "unavailable"
        return out
    mine_s, theirs_s = " ".join(str(mine).split()), " ".join(str(theirs).split())
    if score >= 0.999:
        out["summary"], out["strength"], out["status"] = f"Same category as yours ({theirs_s}).", "Same category as yours", "strong"
    elif score > 0:
        out["summary"] = f"Related category: {theirs_s} vs your {mine_s} ({score * 100:.0f}% of their words overlap)."
        out["strength"], out["status"] = "Related category", "partial"
    else:
        out["summary"] = f"Different category: {theirs_s} vs your {mine_s}."
        out["gap"], out["status"] = "Different category", "weak"
    return out


_BUILDERS = {"skills": _skills_factor, "text": _text_factor, "experience": _experience_factor,
             "budget": _budget_factor, "category": _category_factor}


# ---------------------------------------------------------------------------
# Assembling the explanation
# ---------------------------------------------------------------------------
def _component_scores(rec, direction):
    """The 0-1 score of each factor, exactly as the engine computed it (None = not compared)."""
    scores = {"skills": rec.get("skill_score"),
              "text": rs._text_result(rec.get("text_similarity"))["score"],     # same 0.5 = full match scaling
              "experience": rec.get("experience_score"),
              "budget": rec.get("budget_score")}
    if direction == FREELANCER_TO_PROJECT:
        scores["category"] = rec.get("category_score")
    return scores


def _build(rec, direction, weights, ctx):
    order = ORDER[direction]
    scores = _component_scores(rec, direction)

    # The engine's own combiner and weights - the explanation never has its own formula.
    overall, weights_used = rs.combine_scores(scores, weights)
    if overall is None:
        overall, weights_used = 0.0, {}
    contributions = {k: weights_used[k] * scores[k] * 100 for k in weights_used}
    maximums = {k: weights_used[k] * 100 for k in weights_used}
    points = _largest_remainder(contributions)
    max_points = _largest_remainder(maximums)
    overall_percent = round(overall * 100)
    rescaled = any(abs(weights_used.get(k, 0) - weights[k]) > 1e-9 for k in weights_used)

    factors, strengths, gaps, not_compared = [], [], [], []
    for key in order:
        built = _BUILDERS[key](rec, ctx)
        available = scores[key] is not None
        factors.append({
            "key": key, "label": LABELS[key], "available": available,
            "score": scores[key], "percent": _percent(scores[key]),
            "weight": weights[key], "weight_percent": round(weights[key] * 100),
            "weight_used": weights_used.get(key), "weight_used_percent": (round(weights_used[key] * 100) if available else None),
            "points": points.get(key), "max_points": max_points.get(key),
            "status": built["status"], "summary": built["summary"], "reason": built["reason"],
            "facts": built["facts"], "matching": built.get("matching", []), "missing": built.get("missing", []),
            "shared_terms": built.get("shared_terms", []),
        })
        if built["strength"]:
            strengths.append(built["strength"])
        if built["gap"]:
            gaps.append(built["gap"])
        if not available:
            not_compared.append({"label": LABELS[key], "reason": built["reason"]})

    total_points = round(sum(points.values()), 1)
    notes = [f"{n['label']} was not used: {n['reason']}" for n in not_compared]
    if not_compared:
        notes.append("Because " + ("one factor" if len(not_compared) == 1 else f"{len(not_compared)} factors")
                     + " could not be compared, the weights of the others were scaled up so they still add to 100%.")
    explanation = {
        "direction": direction, "noun": ctx["noun"],
        "overall": {"score": overall, "percent": overall_percent, "points": total_points, "label": score_label(overall_percent)},
        "coverage": {"compared": sum(1 for f in factors if f["available"]), "total": len(order)},
        "strengths": strengths, "gaps": gaps, "not_compared": not_compared,
        "factors": factors, "notes": notes, "weights_rescaled": rescaled,
        "equation": (" + ".join(f"{f['points']:.1f}" for f in factors if f["available"]) + f" = {total_points:.1f}") if weights_used else "",
        "formula": ("Overall score = sum of (each factor's score x its weight) divided by the total weight of the factors "
                    "that could be compared. Each row below shows the points that factor adds."),
    }
    problems = verify_explanation(explanation, rec)
    explanation["problems"] = problems
    explanation["consistent"] = not problems
    explanation["show_breakdown"] = not problems
    if problems:
        logger.warning("Explanation disagrees with the recommendation, breakdown hidden: %s", problems)
    return explanation


def verify_explanation(explanation, rec):
    """
    Check that an explanation agrees with the recommendation it explains. Returns a list of
    problems (empty = consistent). Used at run time (an inconsistent breakdown is not shown) and
    by the tests.
    """
    problems = []
    overall = explanation["overall"]
    if abs(overall["score"] - rec.get("match_score", -1)) > TOLERANCE:
        problems.append(f"overall {overall['score']:.4f} != stored match_score {rec.get('match_score')}")
    if overall["percent"] != rec.get("match_percent"):
        problems.append(f"overall percent {overall['percent']} != match_percent {rec.get('match_percent')}")
    available = [f for f in explanation["factors"] if f["available"]]
    if abs(sum(f["points"] for f in available) - rec.get("match_score", 0) * 100) > POINTS_TOLERANCE:
        problems.append("factor points do not add up to the overall score")
    if abs(sum(f["weight_used"] for f in available) - 1.0) > 1e-9:
        problems.append("re-scaled weights do not add up to 100%")
    if {f["key"] for f in available} != set(rec.get("components_used") or []):
        problems.append("compared factors differ from components_used")
    for f in available:
        if not 0.0 <= f["score"] <= 1.0:
            problems.append(f"{f['key']} score outside 0-1")
    skills = next((f for f in explanation["factors"] if f["key"] == "skills"), None)
    if skills and skills["available"]:
        facts = skills["facts"]
        if facts["required_total"] == 0 or abs(facts["matched_count"] / facts["required_total"] - skills["score"]) > 1e-9:
            problems.append("matching skills do not agree with the skills score")
    return problems


# ---------------------------------------------------------------------------
# Public entry points (one per recommendation direction)
# ---------------------------------------------------------------------------
def explain_client_to_freelancer(rec, project, text_model_used=True):
    """
    Explain a Phase 9 recommendation: why does this FREELANCER fit the client's `project`?
    `rec` is one item of the ranked list; `project` is the project document.
    """
    ctx = {
        "words": _WORDS[CLIENT_TO_FREELANCER], "noun": "project", "is_job": False,
        "text_model_used": text_model_used,
        "person": {"experience_years": rec.get("experience_years"), "hourly_rate": rec.get("hourly_rate"), "category": None},
        "item": {"experience_level": project.get("experience_level") or None,
                 "budget": rs._positive_number(project.get("budget")),
                 "budget_type": str(project.get("budget_type") or "").upper() or None, "category": None},
    }
    return _build(rec, CLIENT_TO_FREELANCER, rs.WEIGHTS, ctx)


def explain_freelancer_to_project(rec, profile, text_model_used=True):
    """
    Explain a Phase 10 recommendation: why does this PROJECT (or real job posting) fit the
    freelancer? `rec` is one ranked item (a platform project, or a real job if it has a job_id);
    `profile` is the freelancer's own summary (skills, experience_years, hourly_rate, category).
    """
    is_job = "job_id" in rec
    ctx = {
        "words": _WORDS[FREELANCER_TO_PROJECT], "noun": "job posting" if is_job else "project", "is_job": is_job,
        "text_model_used": text_model_used,
        "person": {"experience_years": rs._positive_number(profile.get("experience_years")),
                   "hourly_rate": rs._positive_number(profile.get("hourly_rate")),
                   "category": profile.get("category") or None},
        "item": {"experience_level": None if is_job else (rec.get("experience_level") or None),
                 "budget": rec.get("budget_value") if is_job else rec.get("budget"),
                 "budget_type": str((rec.get("job_type") if is_job else rec.get("budget_type")) or "").upper() or None,
                 "category": rec.get("category") or None},
    }
    return _build(rec, FREELANCER_TO_PROJECT, fs.WEIGHTS, ctx)


def _safe(builder, *args):
    """An explanation problem must never break the recommendations page: log it and show none."""
    try:
        return builder(*args)
    except Exception:
        logger.exception("Could not build an explanation")
        return None


def attach_client_explanations(items, project, text_model_used=True):
    """Copy of `items` (Phase 9 recommendations) with an `xai` explanation on each."""
    return [{**item, "xai": _safe(explain_client_to_freelancer, item, project, text_model_used)} for item in items]


def attach_freelancer_explanations(items, profile, text_model_used=True):
    """Copy of `items` (Phase 10 projects or jobs) with an `xai` explanation on each."""
    return [{**item, "xai": _safe(explain_freelancer_to_project, item, profile or {}, text_model_used)} for item in items]
