"""
Phase 11 tests - Explainable AI.

Run from the project root:

    python -m unittest test_phase11 -v

WHAT RUNS WHERE
---------------
* Almost everything uses small SAMPLE data and needs NO MongoDB: skill / missing-data /
  breakdown-maths / both-directions / agreement-with-the-engines tests, the shared-terms
  helper, and rendering of the real templates with sample explanations.
* TestPagesWithExplanations needs MongoDB (skipped automatically otherwise).

KEY IDEA TESTED
---------------
An explanation must AGREE with the score it explains. Many tests run the real Phase 9 / Phase 10
engines, explain every recommendation they produce, and check that the breakdown (factor scores,
points, weights, matched-skill counts, similarity numbers) matches the engine's own numbers.

SAFETY FOR YOUR REAL DATA
-------------------------
TestPagesWithExplanations never writes to your real `freelance_match` database. It redirects the
app to a throw-away database `freelance_match_test_phase11` (created and deleted by the test)
and only READS your real `api_jobs` to prove it is unchanged. Sample freelancers/projects exist
only in that temporary database.
"""

import html
import io
import itertools
import random
import re
import unittest
from unittest import mock

import services.explainability_service as xs
import services.freelancer_recommendation_service as fs
import services.recommendation_service as rs
from ml.model_utils import TfidfModel
from ml.preprocessing import clean_text, preprocess_job, tokenize
from ml.profile_text import prepare_profile_text
from ml.similarity import cosine_scores, shared_terms
from ml.tfidf_vectorizer import fit_tfidf
from test_phase9 import CORPUS, PROJECT, PYTHON_DEV, _CONFIG, freelancer as make_freelancer, make_model
from test_phase10 import ME, P_FLASK, P_PARTIAL, project as make_project, sample_job

EXPECTED_API_JOBS = 53058


# ---------------------------------------------------------------------------
# Helpers: run the REAL engines, then explain what they produced
# ---------------------------------------------------------------------------
def c2f(project, people, model):
    """Phase 9 engine -> list of (recommendation, explanation)."""
    ranked, _ = rs.rank_freelancers(project, people, model)
    return [(r, xs.explain_client_to_freelancer(r, project, model is not None)) for r in ranked]


def f2p(person, projects, model):
    """Phase 10 engine -> list of (recommendation, explanation)."""
    ranked, _ = fs.rank_projects(person, projects, model)
    profile = fs._profile_summary(person)
    return [(r, xs.explain_freelancer_to_project(r, profile, model is not None)) for r in ranked]


def only(pairs, key, value):
    return next(pair for pair in pairs if pair[0][key] == value)


def factor(explanation, key):
    return next(f for f in explanation["factors"] if f["key"] == key)


def f2p_rec_from_match(person, project_, text_result):
    """A Phase 10-style recommendation built from the ENGINE's own match result (for exact-number tests)."""
    m = fs.calculate_project_match_score(person, project_, text_result=text_result)
    rec = {"project_id": "x", "match_score": round(m["overall"], 4), "match_percent": round(m["overall"] * 100),
           "matching_skills": m["skills"]["matching_skills"], "missing_skills": m["skills"]["missing_skills"],
           "skill_score": m["skills"]["score"], "skills_source": m["skills"]["freelancer_skills_source"],
           "required_source": m["skills"]["source"], "text_similarity": m["text"]["similarity"],
           "experience_score": m["experience_score"], "budget_score": m["budget_score"],
           "category_score": m["category_score"], "components_used": m["components_used"], "shared_terms": [],
           "budget": project_.get("budget"), "budget_type": project_.get("budget_type"),
           "experience_level": project_.get("experience_level"), "category": project_.get("category")}
    return rec, fs._profile_summary(person)


def sample_freelancers(n=14):
    skills = ["Python", "Flask", "MongoDB", "REST API"]
    return [make_freelancer(f"p{i:02d}", f"Person {i:02d}", professional_title="Backend Developer",
                            skills=skills[: (i % 4) + 1], experience_years=(i % 6), hourly_rate=20 + 3 * i)
            for i in range(n)]


def sample_projects(n=14):
    skills = ["Python", "Flask", "MongoDB", "REST API"]
    return [make_project(f"q{i:02d}", title=f"Backend project {i:02d}", required_skills=skills[: (i % 4) + 1] + ["Django"] * (i % 2),
                         budget=15 + 4 * i, experience_level=["ENTRY", "INTERMEDIATE", "EXPERT"][i % 3],
                         category=["Web Development", "Back-End Development", "Graphic Design"][i % 3]) for i in range(n)]


# =============================================================================
# 1. Exact and partial skill explanations
# =============================================================================
class TestSkillExplanations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_exact_match_is_explained_with_every_skill(self):
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], self.model), "freelancer_id", "py")
        skills = factor(e, "skills")
        self.assertEqual(skills["status"], "strong")
        self.assertEqual(skills["percent"], 100)
        self.assertEqual(skills["matching"], ["Python", "Flask", "MongoDB", "REST API"])
        self.assertEqual(skills["missing"], [])
        self.assertIn("lists 4 of the 4 required skills: Python, Flask, MongoDB, REST API.", skills["summary"])
        self.assertIn("All 4 required skills matched", e["strengths"])
        self.assertFalse(any(g.startswith("Missing") for g in e["gaps"]))

    def test_partial_match_names_matching_and_missing_skills(self):
        person = make_freelancer("half", "Half Match", skills=["Python", "Flask"], bio="python flask developer")
        rec, e = only(c2f(PROJECT, [person], self.model), "freelancer_id", "half")
        skills = factor(e, "skills")
        self.assertEqual(skills["status"], "partial")
        self.assertEqual(skills["percent"], 50)
        self.assertEqual((skills["matching"], skills["missing"]), (["Python", "Flask"], ["MongoDB", "REST API"]))
        self.assertIn("lists 2 of the 4 required skills: Python, Flask. Not listed: MongoDB, REST API.", skills["summary"])
        self.assertIn("2 of 4 required skills matched", e["strengths"])
        self.assertIn("Missing: MongoDB, REST API", e["gaps"])

    def test_no_matching_skills_is_stated_plainly(self):
        person = make_freelancer("none", "No Overlap", skills=["Photoshop"], professional_title="Backend Developer",
                                 bio="flask rest api developer python backend")                 # eligible through text only
        rec, e = only(c2f(PROJECT, [person], self.model), "freelancer_id", "none")
        skills = factor(e, "skills")
        self.assertEqual((skills["status"], skills["percent"]), ("weak", 0))
        self.assertEqual(skills["points"], 0.0)
        self.assertIn("None of the 4 required skills appear in their skills.", skills["summary"])
        self.assertEqual(skills["matching"], [])

    def test_skills_found_in_the_bio_are_labelled_as_such(self):
        person = make_freelancer("bio", "Bio Only", skills=[], professional_title="Python Developer",
                                 bio="I write Flask APIs with MongoDB.")
        rec, e = only(c2f(PROJECT, [person], self.model), "freelancer_id", "bio")
        self.assertIn("found in their profile text rather than in a skills list", factor(e, "skills")["summary"])

    def test_skills_mentioned_in_the_description_are_labelled_as_such(self):
        project = {"title": "Backend work", "description": "Build an API using Python and Flask.", "required_skills": []}
        rec, e = only(c2f(project, [make_freelancer("a", "A", skills=["Python"])], self.model), "freelancer_id", "a")
        self.assertIn("1 of the 2 skills mentioned in the project description: Python.", factor(e, "skills")["summary"])

    def test_freelancer_to_project_uses_second_person(self):
        pairs = f2p(ME, [P_PARTIAL], self.model)
        rec, e = pairs[0]
        skills = factor(e, "skills")
        self.assertIn("You list 2 of the 4 required skills: Python, REST API. Not listed: Django, PostgreSQL.", skills["summary"])


# =============================================================================
# 2. Missing profile / project information is stated, never hidden or invented
# =============================================================================
class TestMissingInformation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.sparse = make_freelancer("sparse", "Sparse", professional_title="Python Developer", skills=["Python", "Flask", "MongoDB"],
                                     bio="I write Python and Flask APIs.")            # no experience, no rate, no category

    def test_missing_experience_and_rate_are_listed_with_reasons(self):
        rec, e = only(c2f(PROJECT, [self.sparse], self.model), "freelancer_id", "sparse")
        exp, budget = factor(e, "experience"), factor(e, "budget")
        for f in (exp, budget):
            self.assertFalse(f["available"])
            self.assertEqual((f["status"], f["points"], f["score"], f["weight_used"]), ("unavailable", None, None, None))
        self.assertIn("has not entered any years of experience (a value of 0 is treated as 'not provided')", exp["reason"])
        self.assertIn("has not entered an hourly rate", budget["reason"])
        self.assertEqual([n["label"] for n in e["not_compared"]], ["Experience", "Budget"])
        self.assertTrue(e["weights_rescaled"])
        self.assertTrue(any("scaled up so they still add to 100%" in n for n in e["notes"]))
        self.assertTrue(any(n.startswith("Experience was not used:") for n in e["notes"]))

    def test_coverage_says_how_many_factors_the_score_rests_on(self):
        rec, e = only(c2f(PROJECT, [self.sparse], self.model), "freelancer_id", "sparse")
        self.assertEqual(e["coverage"], {"compared": 2, "total": 4})
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], self.model), "freelancer_id", "py")
        self.assertEqual(e["coverage"], {"compared": 4, "total": 4})
        rec, e = only(f2p(ME, [make_project("fx", budget_type="FIXED", experience_level=None, category=None)], self.model), "project_id", "fx")
        self.assertEqual(e["coverage"], {"compared": 2, "total": 5})

    def test_rescaled_weights_are_shown(self):
        rec, e = only(c2f(PROJECT, [self.sparse], self.model), "freelancer_id", "sparse")
        skills, text = factor(e, "skills"), factor(e, "text")
        self.assertEqual((skills["weight_percent"], text["weight_percent"]), (45, 30))                 # normal weights
        self.assertEqual((skills["weight_used_percent"], text["weight_used_percent"]), (60, 40))       # 45/75 and 30/75
        self.assertAlmostEqual(sum(f["max_points"] for f in e["factors"] if f["available"]), 100.0)

    def test_fixed_price_project_explains_why_budget_is_not_compared(self):
        project = make_project("fixed", budget_type="FIXED", budget=800)
        rec, e = only(f2p(ME, [project], self.model), "project_id", "fixed")
        reason = factor(e, "budget")["reason"]
        self.assertIn("fixed price ($800)", reason)
        self.assertIn("cannot be compared with an hourly rate", reason)

    def test_missing_budget_type_level_category_and_text_reasons(self):
        project = make_project("bare", budget_type=None, budget=None, experience_level=None, category=None)
        rec, e = only(f2p(ME, [project], self.model), "project_id", "bare")
        self.assertIn("does not say whether its budget is hourly or fixed", factor(e, "budget")["reason"])
        self.assertIn("does not state an experience level", factor(e, "experience")["reason"])
        self.assertIn("project has no category", factor(e, "category")["reason"])
        no_rate = make_project("hourly", budget_type="HOURLY", budget=30)
        rec, e = only(f2p(make_freelancer("m", "M", skills=["Python", "Flask"]), [no_rate], self.model), "project_id", "hourly")
        self.assertIn("You have not entered an hourly rate", factor(e, "budget")["reason"])
        self.assertIn("You have not set a category", factor(e, "category")["reason"])
        no_budget = make_project("nb", budget_type="HOURLY", budget=None)
        self.assertIn("states no hourly budget", factor(only(f2p(ME, [no_budget], self.model), "project_id", "nb")[1], "budget")["reason"])

    def test_missing_text_model_is_explained(self):
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], None), "freelancer_id", "py")
        text = factor(e, "text")
        self.assertFalse(text["available"])
        self.assertIn("TF-IDF text model has not been trained", text["reason"])
        self.assertAlmostEqual(sum(f["weight_used"] for f in e["factors"] if f["available"]), 1.0)
        self.assertTrue(e["consistent"])

    def test_words_unknown_to_the_text_model_are_explained(self):
        """Skills can match while NONE of the words are in the model's vocabulary (a model trained on other topics)."""
        other_vectorizer, other_matrix = fit_tfidf(["logo design branding illustrator", "seo google ranking backlink",
                                                    "video editor tiktok short content"], _CONFIG)
        other = TfidfModel(vectorizer=other_vectorizer, matrix=other_matrix, job_ids=["a", "b", "c"], metadata={})
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], other), "freelancer_id", "py")
        text = factor(e, "text")
        self.assertFalse(text["available"])
        self.assertIn("none of its words are known to the text model", text["reason"])
        self.assertTrue(factor(e, "skills")["available"])               # the explanation still rests on the skills
        self.assertTrue(e["consistent"], e["problems"])
        self.assertEqual(rec["components_used"], ["skills", "experience", "budget"])

    def test_real_job_postings_state_what_the_dataset_lacks(self):
        job = sample_job("j1")
        ranked = fs.rank_jobs(ME, [job], {"j1": 0.4}, self.model)
        rec = ranked[0]
        e = xs.explain_freelancer_to_project(rec, fs._profile_summary(ME), True)
        self.assertEqual(e["noun"], "job posting")
        self.assertIn("Upwork postings in the dataset do not state an experience level", factor(e, "experience")["reason"])
        self.assertIn("up to $40/h", factor(e, "budget")["summary"])
        self.assertIn("job posting description", factor(e, "text")["summary"])
        no_type = sample_job("j2", api={"is_hourly": None, "hourly_low": None, "hourly_high": None})
        rec2 = fs.rank_jobs(ME, [no_type], {"j2": 0.4}, self.model)[0]
        e2 = xs.explain_freelancer_to_project(rec2, fs._profile_summary(ME), True)
        self.assertIn("does not say whether its budget is hourly or fixed", factor(e2, "budget")["reason"])

    def test_nothing_is_invented(self):
        """Every skill, word, number and field in an explanation traces back to the inputs."""
        people = sample_freelancers(8) + [self.sparse, PYTHON_DEV]
        for rec, e in c2f(PROJECT, people, self.model):
            skills = factor(e, "skills")
            self.assertTrue(set(skills["matching"]) <= set(rec["matching_skills"]))
            self.assertTrue(set(skills["missing"]) <= set(rec["missing_skills"]))
            blob = repr(e).lower()
            for banned in ("rating", "review", "stars", "testimonial", "hired", "clients said"):
                self.assertNotIn(banned, blob)
            for f in e["factors"]:
                if not f["available"]:
                    self.assertIsNone(f["score"])
                    self.assertIsNone(f["points"])
                    self.assertTrue(f["reason"])                     # a reason is ALWAYS given
        # without any experience / rate on the profile, no experience or budget figures appear at all
        rec, e = only(c2f(PROJECT, [self.sparse], self.model), "freelancer_id", "sparse")
        for key in ("experience", "budget"):
            self.assertNotRegex(factor(e, key)["summary"], r"\d+ years? of experience|\$\d")


# =============================================================================
# 3. Score breakdown calculations
# =============================================================================
class TestScoreBreakdown(unittest.TestCase):
    def test_worked_example_matches_the_documented_numbers(self):
        """3 of 4 skills, cosine 0.35, experience and budget fit, related category (the Phase 10 README example)."""
        project_ = make_project(required_skills=["Python", "Flask", "MongoDB", "Django"], category="Back-End Development")
        person = make_freelancer(skills=["Python", "Flask", "MongoDB"], experience_years=2, hourly_rate=25, category="Web Development")
        rec, profile = f2p_rec_from_match(person, project_, {"similarity": 0.35, "score": 0.7})
        e = xs.explain_freelancer_to_project(rec, profile, True)
        self.assertTrue(e["consistent"], e["problems"])
        self.assertAlmostEqual(e["overall"]["score"], 0.7641666667, places=9)
        self.assertEqual(e["overall"]["percent"], 76)
        pts = {f["key"]: f["points"] for f in e["factors"]}
        self.assertEqual(pts, {"skills": 33.7, "text": 21.0, "experience": 10.0, "budget": 10.0, "category": 1.7})
        self.assertEqual(e["equation"], "33.7 + 21.0 + 10.0 + 10.0 + 1.7 = 76.4")
        self.assertEqual(e["overall"]["points"], 76.4)
        self.assertEqual(factor(e, "category")["percent"], 33)
        self.assertEqual(factor(e, "text")["percent"], 70)
        self.assertEqual([f["weight_percent"] for f in e["factors"]], [45, 30, 10, 10, 5])

    def test_displayed_points_always_add_up_exactly(self):
        rng = random.Random(11)
        for _ in range(300):
            scores = {k: rng.random() for k in ("a", "b", "c", "d", "e")}
            weights = {k: v for k, v in zip(scores, (0.45, 0.30, 0.10, 0.10, 0.05))}
            overall, used = rs.combine_scores(scores, weights)
            raw = {k: used[k] * scores[k] * 100 for k in used}
            rounded = xs._largest_remainder(raw)
            self.assertAlmostEqual(sum(rounded.values()), round(overall * 100, 1), places=9)
            for k in raw:
                self.assertLess(abs(rounded[k] - raw[k]), 0.1 + 1e-9)

    def test_contributions_follow_the_engines_own_weights_not_a_copy(self):
        """Change the engine's weights: the engine's score and the explanation both change, and still agree."""
        person, project_ = ME, make_project(required_skills=["Python", "Flask"], budget=20)
        rec_before, profile = f2p_rec_from_match(person, project_, {"similarity": 0.3, "score": 0.6})
        before = xs.explain_freelancer_to_project(rec_before, profile, True)
        with mock.patch.dict(fs.WEIGHTS, {"skills": 0.20, "text": 0.20, "experience": 0.20, "budget": 0.30, "category": 0.10}):
            rec_after, _ = f2p_rec_from_match(person, project_, {"similarity": 0.3, "score": 0.6})
            after = xs.explain_freelancer_to_project(rec_after, profile, True)
        self.assertTrue(before["consistent"] and after["consistent"], after["problems"])
        self.assertEqual([f["weight_percent"] for f in after["factors"]], [20, 20, 20, 30, 10])
        self.assertNotEqual(before["overall"]["score"], after["overall"]["score"])
        self.assertEqual(after["overall"]["percent"], rec_after["match_percent"])

    def test_breakdown_agrees_with_the_engine_for_every_combination(self):
        count = 0
        for skills, years, rate, sim, cat in itertools.product(
                [[], ["Python"], ["Python", "Flask", "MongoDB", "REST API"]], [0, 1, 30], [None, 5, 500],
                [None, 0.0, 0.2, 5.0], ["", "Web Development", "Graphic Design"]):
            person = make_freelancer(skills=skills, experience_years=years, hourly_rate=rate, category=cat)
            text = {"similarity": sim, "score": None if sim is None else min(1.0, sim / 0.5)}
            m = fs.calculate_project_match_score(person, make_project(), text_result=text)
            if not m["eligible"]:
                continue
            rec, profile = f2p_rec_from_match(person, make_project(), text)
            e = xs.explain_freelancer_to_project(rec, profile, True)
            self.assertTrue(e["consistent"], (skills, years, rate, sim, cat, e["problems"]))
            self.assertEqual(e["overall"]["percent"], rec["match_percent"])
            count += 1
        self.assertGreater(count, 100)

    def test_unavailable_factors_have_no_points_and_available_weights_sum_to_100(self):
        project_ = make_project(budget_type="FIXED", experience_level=None, category=None)
        person = make_freelancer(skills=["Python", "Flask", "MongoDB"])
        rec, profile = f2p_rec_from_match(person, project_, {"similarity": 0.4, "score": 0.8})
        e = xs.explain_freelancer_to_project(rec, profile, True)
        available = [f for f in e["factors"] if f["available"]]
        self.assertEqual([f["key"] for f in available], ["skills", "text"])
        self.assertAlmostEqual(sum(f["max_points"] for f in available), 100.0)
        self.assertAlmostEqual(sum(f["weight_used"] for f in available), 1.0)
        self.assertEqual(sum(f["points"] for f in available), e["overall"]["points"])
        for f in e["factors"]:
            if not f["available"]:
                self.assertIsNone(f["points"])

    def test_a_disagreeing_breakdown_is_detected_and_hidden(self):
        rec, profile = f2p_rec_from_match(ME, make_project(), {"similarity": 0.4, "score": 0.8})
        self.assertEqual(xs.verify_explanation(xs.explain_freelancer_to_project(rec, profile, True), rec), [])
        for tamper, expected in (({"match_score": rec["match_score"] + 0.05}, "match_score"),
                                 ({"match_percent": rec["match_percent"] + 5}, "percent"),
                                 ({"components_used": ["skills"]}, "components_used"),
                                 ({"matching_skills": rec["matching_skills"][:1],
                                   "missing_skills": rec["missing_skills"] + ["Invented"]}, "matching skills")):
            bad = {**rec, **tamper}
            e = xs.explain_freelancer_to_project(bad, profile, True)
            self.assertFalse(e["consistent"], tamper)
            self.assertFalse(e["show_breakdown"], tamper)
            self.assertTrue(any(expected in p for p in e["problems"]), (tamper, e["problems"]))

    def test_label_thresholds(self):
        self.assertEqual([xs.score_label(p) for p in (100, 80, 79, 60, 59, 40, 39, 0)],
                         ["Strong match", "Strong match", "Good match", "Good match", "Moderate match",
                          "Moderate match", "Weak match", "Weak match"])


# =============================================================================
# 4. Both recommendation directions, explained from the real engines
# =============================================================================
class TestBothDirections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_client_to_freelancer_has_four_factors_and_third_person(self):
        pairs = c2f(PROJECT, sample_freelancers(14) + [PYTHON_DEV], self.model)
        self.assertGreaterEqual(len(pairs), 10)
        for rec, e in pairs:
            self.assertEqual(e["direction"], "client_to_freelancer")
            self.assertEqual([f["key"] for f in e["factors"]], ["skills", "text", "experience", "budget"])
            self.assertTrue(e["consistent"], e["problems"])
            self.assertEqual(e["overall"]["percent"], rec["match_percent"])
            self.assertNotRegex(factor(e, "skills")["summary"], r"\bYou\b|\byour\b")

    def test_freelancer_to_project_has_five_factors_and_second_person(self):
        pairs = f2p(ME, sample_projects(14) + [P_FLASK, P_PARTIAL], self.model)
        self.assertGreaterEqual(len(pairs), 10)
        for rec, e in pairs:
            self.assertEqual(e["direction"], "freelancer_to_project")
            self.assertEqual([f["key"] for f in e["factors"]], ["skills", "text", "experience", "budget", "category"])
            self.assertTrue(e["consistent"], e["problems"])
            self.assertEqual(e["overall"]["percent"], rec["match_percent"])
            self.assertRegex(factor(e, "skills")["summary"], r"\bYou\b")

    def test_real_job_recommendations_are_explained_too(self):
        jobs = [sample_job("a"), sample_job("b", "Django app", processed={"listed_skills": ["Python", "Django", "Celery"]}),
                sample_job("c", "No range", api={"hourly_low": None, "hourly_high": None, "is_hourly": False, "budget": 500.0})]
        ranked = fs.rank_jobs(ME, jobs, {"a": 0.45, "b": 0.2, "c": 0.35}, self.model)
        self.assertEqual(len(ranked), 3)
        for rec in ranked:
            e = xs.explain_freelancer_to_project(rec, fs._profile_summary(ME), True)
            self.assertTrue(e["consistent"], e["problems"])
            self.assertEqual(e["overall"]["percent"], rec["match_percent"])
            self.assertFalse(factor(e, "experience")["available"])
        fixed = next(r for r in ranked if r["job_id"] == "c")
        self.assertIn("fixed price ($500)", factor(xs.explain_freelancer_to_project(fixed, fs._profile_summary(ME), True), "budget")["reason"])

    def test_category_factor_wording(self):
        def cat(theirs):
            rec, e = only(f2p(ME, [make_project("c", category=theirs)], self.model), "project_id", "c")
            return factor(e, "category")
        same, related, different = cat("web  development"), cat("Back-End Development"), cat("Graphic Design")
        self.assertEqual((same["status"], same["percent"]), ("strong", 100))
        self.assertIn("Same category as yours", same["summary"])
        self.assertEqual((related["status"], related["percent"]), ("partial", 33))
        self.assertIn("Related category: Back-End Development vs your Web Development", related["summary"])
        self.assertEqual((different["status"], different["percent"]), ("weak", 0))
        self.assertIn("Different category: Graphic Design vs your Web Development", different["summary"])

    def test_experience_and_budget_sentences(self):
        proj = make_project("e", experience_level="EXPERT", budget=10)
        rec, e = only(f2p(ME, [proj], self.model), "project_id", "e")
        self.assertIn("You have 2 years of experience; the project asks for expert level (about 5+ years). That is 40% of the requested years.",
                      factor(e, "experience")["summary"])
        self.assertIn("Your hourly rate of $25/h is 150% above the project's hourly budget of $10/h, so this factor scores 0%.",
                      factor(e, "budget")["summary"])
        self.assertIn("Experience is below the requested level (2 years of about 5)", e["gaps"])
        self.assertIn("Rate is 150% above the hourly budget", e["gaps"])
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], self.model), "freelancer_id", "py")
        self.assertIn("This freelancer's hourly rate of $25/h is within the project's hourly budget of $30/h.", factor(e, "budget")["summary"])

    def test_the_same_score_is_explained_identically_in_the_stored_form(self):
        """An explanation can be rebuilt later from a stored recommendation's fields (no live data needed)."""
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], self.model), "freelancer_id", "py")
        rebuilt = xs.explain_client_to_freelancer({k: v for k, v in rec.items()}, PROJECT, True)
        self.assertEqual(rebuilt["overall"], e["overall"])
        self.assertEqual([f["points"] for f in rebuilt["factors"]], [f["points"] for f in e["factors"]])


# =============================================================================
# 5. Explanations agree with the scores AND with the existing explanation sentences
# =============================================================================
class TestAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.c2f = c2f(PROJECT, sample_freelancers(14) + [PYTHON_DEV, make_freelancer("bio", "Bio", skills=[], bio="Python Flask developer")], cls.model)
        cls.f2p = f2p(ME, sample_projects(14) + [P_FLASK, P_PARTIAL], cls.model)

    def test_factor_scores_equal_the_engines_component_scores(self):
        for rec, e in self.c2f + self.f2p:
            self.assertEqual(factor(e, "skills")["score"], rec["skill_score"])
            self.assertEqual(factor(e, "experience")["score"], rec["experience_score"])
            self.assertEqual(factor(e, "budget")["score"], rec["budget_score"])
            sim = rec["text_similarity"]
            self.assertEqual(factor(e, "text")["score"], None if sim is None else min(1.0, sim / rs.TEXT_SIM_FULL))
            self.assertEqual(sorted(f["key"] for f in e["factors"] if f["available"]), sorted(rec["components_used"]))
            self.assertAlmostEqual(e["overall"]["score"], rec["match_score"], places=4)
            self.assertAlmostEqual(sum(f["points"] for f in e["factors"] if f["available"]), rec["match_score"] * 100, delta=0.1)

    def test_skill_counts_agree_with_the_existing_why_this_match_sentence(self):
        for rec, e in self.c2f:
            facts = factor(e, "skills")["facts"]
            old = re.search(r"Matches (\d+) of (\d+)", rec["explanation"])
            if old:
                self.assertEqual((int(old.group(1)), int(old.group(2))), (facts["matched_count"], facts["required_total"]))
            else:
                self.assertEqual(facts["matched_count"], 0)
        for rec, e in self.f2p:
            facts = factor(e, "skills")["facts"]
            old = re.search(r"You match (\d+) of (\d+)", rec["explanation"])
            if old:
                self.assertEqual((int(old.group(1)), int(old.group(2))), (facts["matched_count"], facts["required_total"]))

    def test_other_facts_agree_with_the_existing_sentence(self):
        for rec, e in self.c2f + self.f2p:
            old = rec["explanation"]
            self.assertEqual(factor(e, "experience")["available"], "of experience" in old)
            self.assertEqual(factor(e, "budget")["available"], "hourly" in old and "rate" in old.lower())
            sim = rec["text_similarity"]
            if sim is not None and sim >= rs.MIN_TEXT_SIM:
                self.assertIn(f"similarity {sim:.2f}", old)
                self.assertIn(f"cosine similarity {sim:.2f}", factor(e, "text")["summary"])
            else:
                self.assertNotIn("similarity 0", old)
        for rec, e in self.f2p:
            cat = factor(e, "category")
            old = rec["explanation"]
            self.assertEqual(cat["available"], any(w in old for w in ("Same category", "Related category", "Different category")))
            if cat["available"]:
                keyword = "Same" if cat["status"] == "strong" else "Related" if cat["status"] == "partial" else "Different"
                self.assertIn(f"{keyword} category", old)

    def test_the_largest_contributor_is_really_the_largest(self):
        for rec, e in self.c2f + self.f2p:
            available = [f for f in e["factors"] if f["available"]]
            best = max(available, key=lambda f: f["weight_used"] * f["score"])
            self.assertEqual(best["points"], max(f["points"] for f in available))

    def test_every_recommendation_is_consistent(self):
        for rec, e in self.c2f + self.f2p:
            self.assertEqual(xs.verify_explanation(e, rec), [])
            self.assertTrue(e["show_breakdown"])


# =============================================================================
# Which words explain the text similarity?
# =============================================================================
class TestSharedTerms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_shares_add_up_to_the_cosine_similarity(self):
        a, b = "python flask api backend developer mongodb rest", "flask rest api developer python backend"
        terms = shared_terms(self.model, a, b, k=1000)
        self.assertAlmostEqual(sum(t["share"] for t in terms), 1.0, places=6)
        cosine = float(cosine_scores(self.model.transform(a), self.model.transform(b))[0])
        self.assertGreater(cosine, 0.2)
        shares = [t["share"] for t in terms]
        self.assertEqual(shares, sorted(shares, reverse=True))
        # each term's absolute contribution (share x cosine) is one addend of the dot product
        va, vb = self.model.transform(a), self.model.transform(b)
        names = self.model.vectorizer.get_feature_names_out()
        for t in terms[:3]:
            i = list(names).index(t["term"])
            self.assertAlmostEqual(t["share"] * cosine, float(va[0, i] * vb[0, i]), places=6)

    def test_only_words_present_in_both_texts_are_listed(self):
        terms = shared_terms(self.model, "python flask api backend", "flask rest api developer", k=10)
        words_a, words_b = {"python", "flask", "api", "backend"}, {"flask", "rest", "api", "developer"}
        for t in terms:
            for word in t["term"].split():
                self.assertIn(word, words_a & words_b, t)
        self.assertTrue({"flask", "api"} <= {t["term"] for t in terms})

    def test_no_overlap_or_unusable_input_gives_an_empty_list(self):
        self.assertEqual(shared_terms(self.model, "logo design branding", "python flask api"), [])
        self.assertEqual(shared_terms(self.model, "", "python flask"), [])
        self.assertEqual(shared_terms(self.model, None, "python flask"), [])
        self.assertEqual(shared_terms(self.model, "zzzz qqqq", "python flask"), [])
        self.assertEqual(shared_terms(None, "python flask", "python flask"), [])

    def test_k_limits_the_result(self):
        self.assertLessEqual(len(shared_terms(self.model, "python flask api backend developer", "python flask api backend developer", k=3)), 3)

    def test_engines_attach_words_that_really_occur_in_both_texts(self):
        for rec, e in c2f(PROJECT, [PYTHON_DEV], self.model) + f2p(ME, [P_FLASK], self.model):
            self.assertTrue(rec["shared_terms"])
            terms = factor(e, "text")["shared_terms"]
            self.assertEqual(terms, rec["shared_terms"])
            profile_words = set(prepare_profile_text(PYTHON_DEV if "freelancer_id" in rec else ME).split())
            project_words = set(rs.project_text(PROJECT if "freelancer_id" in rec else P_FLASK).split())
            for t in terms:
                for word in t["term"].split():
                    self.assertIn(word, profile_words)
                    self.assertIn(word, project_words)
            self.assertIn("Words that drive the match:", factor(e, "text")["summary"])

    def test_only_the_top_results_carry_word_level_explanations(self):
        people = [make_freelancer(f"f{i:03d}", f"P{i:03d}", skills=["Python"], professional_title="Python developer") for i in range(rs.SHARED_TERMS_LIMIT + 10)]
        ranked, _ = rs.rank_freelancers(PROJECT, people, self.model)
        self.assertEqual(len(ranked), rs.SHARED_TERMS_LIMIT + 10)
        self.assertTrue(all(r["shared_terms"] for r in ranked[:rs.SHARED_TERMS_LIMIT]))
        self.assertTrue(all(r["shared_terms"] == [] for r in ranked[rs.SHARED_TERMS_LIMIT:]))

    def test_without_a_model_there_are_no_terms_and_no_claims(self):
        rec, e = only(c2f(PROJECT, [PYTHON_DEV], None), "freelancer_id", "py")
        self.assertEqual(rec["shared_terms"], [])
        self.assertEqual(factor(e, "text")["shared_terms"], [])
        self.assertNotIn("Words that drive", factor(e, "text")["summary"])


# =============================================================================
# 5b. The real templates, rendered with sample explanations (no database, no server)
# =============================================================================
class TestTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_module
        cls.app = app_module.app
        cls.app.config["CSRF_ENABLED"] = False      # Phase 14: these older tests post forms without a token (CSRF is tested in test_phase13_14)
        cls.model = make_model()

    def _render_partial(self, xai, xai_id="abc"):
        from flask import render_template
        with self.app.test_request_context("/"):
            return render_template("_score_breakdown.html", xai=xai, xai_id=xai_id)

    def _sample(self):
        person = make_freelancer("sparse", "Sparse", skills=["Python", "Flask"], bio="python flask developer")
        rec, e = only(c2f(PROJECT, [person], self.model), "freelancer_id", "sparse")
        return rec, e

    def test_partial_shows_overall_factors_points_tags_and_notes(self):
        rec, e = self._sample()
        html = self._render_partial(e)
        self.assertIn(e["overall"]["label"], html)
        self.assertIn("How was this score calculated?", html)
        for f in e["factors"]:
            self.assertIn(f["label"], html)
        for f in e["factors"]:
            if f["available"]:
                self.assertIn(f"+{f['points']:.1f}", html)
                self.assertIn(f"width: {f['percent']}%", html)
        self.assertIn(e["equation"], html)
        self.assertIn(f"{e['overall']['percent']}% overall", html)
        self.assertIn("fm-skill-chip--match", html)                 # matching skill tag
        self.assertIn("fm-skill-chip--missing", html)               # missing skill tag
        self.assertIn("Not compared: Experience, Budget", html)
        self.assertIn("not compared", html)
        self.assertIn("normally 45%", html)                         # re-scaled weight is explained
        self.assertIn('id="xai-abc"', html)
        self.assertIn('data-bs-target="#xai-abc"', html)
        self.assertNotIn("None", html)

    def test_evidence_coverage_is_shown_only_when_factors_were_skipped(self):
        rec, e = self._sample()                                     # sparse profile: 2 of 4 factors compared
        self.assertIn("based on 2 of 4 factors", self._render_partial(e))
        rec, full = only(c2f(PROJECT, [PYTHON_DEV], self.model), "freelancer_id", "py")
        self.assertNotIn("based on", self._render_partial(full))     # all 4 compared: nothing to qualify

    def test_user_supplied_text_is_escaped(self):
        rec, e = self._sample()
        nasty = "<script>alert(1)</script>"
        e = {**e, "strengths": [nasty], "factors": [{**f, "summary": nasty, "matching": [nasty], "missing": [nasty],
                                                       "shared_terms": [{"term": nasty, "share": 0.5}]} for f in e["factors"]]}
        html = self._render_partial(e)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_inconsistent_breakdown_is_hidden_but_the_glance_stays(self):
        rec, e = self._sample()
        bad = xs.explain_client_to_freelancer({**rec, "match_score": 0.01, "match_percent": 1}, PROJECT, True)
        html = self._render_partial(bad)
        self.assertFalse(bad["show_breakdown"])
        self.assertNotIn("How was this score calculated?", html)
        self.assertNotIn("fm-xai-panel", html)

    def test_no_explanation_renders_nothing(self):
        self.assertEqual(self._render_partial(None).strip(), "")

    def test_collapse_ids_are_unique_per_card(self):
        rec, e = self._sample()
        self.assertNotEqual(re.search(r'id="(xai-[^"]+)"', self._render_partial(e, "one")).group(1),
                            re.search(r'id="(xai-[^"]+)"', self._render_partial(e, "two")).group(1))

    def test_client_recommendations_page_includes_the_explanation(self):
        from flask import render_template
        from utils.pagination import paginate
        people = [PYTHON_DEV, make_freelancer("sparse", "Sparse", skills=["Python", "Flask"], bio="python flask developer")]
        pairs = c2f(PROJECT, people, self.model)
        items = xs.attach_client_explanations([r for r, _ in pairs], PROJECT, True)
        result = {"total_eligible": len(items), "total_candidates": 2, "excluded": {"incomplete_profile": 0, "not_relevant": 0}, "warnings": []}
        with self.app.test_request_context("/"):
            html = render_template("client_recommendations.html", project={**PROJECT, "_id": "64b64b64b64b64b64b64b64b"},
                                   result=result, items=items, pagination=paginate(len(items), 1, 10), is_admin=False)
        self.assertEqual(html.count("How was this score calculated?"), 2 + 1)         # one per card + the intro sentence
        self.assertEqual(html.count('class="fm-rec-card"'), 2)
        for rec in items:
            self.assertIn(f"{rec['match_percent']}%", html)
            self.assertIn(rec["xai"]["equation"], html)
        self.assertIn("Why this match", html)                                          # the existing sentence is still there

    def test_freelancer_recommendations_page_includes_the_explanation_for_projects_and_jobs(self):
        from flask import render_template
        from utils.pagination import paginate
        profile = fs._profile_summary(ME)
        for source, items_raw in (("projects", [r for r, _ in f2p(ME, [P_FLASK, P_PARTIAL], self.model)]),
                                  ("jobs", fs.rank_jobs(ME, [sample_job("jx")], {"jx": 0.4}, self.model))):
            items = xs.attach_freelancer_explanations(items_raw, profile, True)
            result = {"profile": profile, "profile_ready": True, "warnings": [], "recommendations": items, "total_eligible": len(items),
                      "total_candidates": len(items), "excluded": {"not_open": 0, "not_relevant": 0}, "already_applied": 0}
            with self.app.test_request_context("/"):
                html = render_template("freelancer_recommended_projects.html", source=source, result=result, items=items,
                                       pagination=paginate(len(items), 1, 10))
            self.assertEqual(html.count('class="fm-rec-card"'), len(items), source)
            self.assertEqual(html.count("How was this score calculated?"), len(items) + 1, source)
            self.assertIn("Category", html)
            for rec in items:
                self.assertIn(rec["xai"]["equation"], html)
        self.assertIn("Upwork postings in the dataset do not state an experience level", html)   # the jobs page


# =============================================================================
# 6. Existing Phase 1-10 functionality remains intact
# =============================================================================
class TestExistingFeaturesStillWork(unittest.TestCase):
    @staticmethod
    def _run(module_name, class_names):
        module = __import__(module_name, fromlist=["x"])
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(getattr(module, n)) for n in class_names)
        return unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)

    def _assert_ok(self, result):
        self.assertGreater(result.testsRun, 0)
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)

    def test_phase7_to_phase10_unit_tests_still_pass(self):
        self._assert_ok(self._run("test_phase7", ["TestCleaning", "TestTokenizer", "TestDescriptionParsing",
                                                  "TestSkillExtraction", "TestPreprocessJob"]))
        self._assert_ok(self._run("ml.test_similarity", ["TestTfidfFitting", "TestCosineSimilarity", "TestModelStorage",
                                                         "TestRebuildLogic", "TestProfileText"]))
        self._assert_ok(self._run("test_phase9", ["TestSkillMatching", "TestExperienceAndBudget", "TestTextSimilarity",
                                                  "TestCombinedScore", "TestRanking", "TestExplanation", "TestModelLoading"]))
        self._assert_ok(self._run("test_phase10", ["TestSkillMatching", "TestTextSimilarity", "TestExperienceBudgetCategory",
                                                   "TestCombinedScore", "TestRanking", "TestExplanation", "TestRealJobScoring"]))

    def test_existing_explanation_sentences_are_unchanged(self):
        """Phase 11 adds to the recommendations; the existing 'Why this match' text is untouched."""
        model = make_model()
        rec, _ = only(c2f(PROJECT, [PYTHON_DEV], model), "freelancer_id", "py")
        self.assertEqual(rec["explanation"], rs.generate_recommendation_explanation(PROJECT, PYTHON_DEV, model=model))
        rec, _ = only(f2p(ME, [P_FLASK], model), "project_id", "flask")
        self.assertEqual(rec["explanation"], fs.generate_project_recommendation_explanation(ME, P_FLASK, model=model))

    def test_flask_app_and_routes_still_registered(self):
        import app as app_module
        flask_app = app_module.app
        self.assertTrue({"auth", "client", "freelancer", "admin", "projects", "freelancers", "jobs"} <= set(flask_app.blueprints))
        for endpoint in ("client.project_recommendations", "freelancer.recommended_projects"):
            self.assertIn(endpoint, flask_app.view_functions)
        client = flask_app.test_client()
        for path in ("/", "/login", "/register"):
            self.assertEqual(client.get(path).status_code, 200, path)
        for path in ("/freelancer/recommendations", "/client/projects/64b64b64b64b64b64b64b64b/recommendations"):
            response = client.get(path)
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"], path)

    def test_explanations_never_break_a_page(self):
        """A malformed recommendation is flagged and its breakdown hidden; a crash inside the builder gives no explanation."""
        malformed = {"match_score": 0.5}                             # not a real recommendation
        items = xs.attach_client_explanations([malformed], PROJECT, True)
        self.assertFalse(items[0]["xai"]["show_breakdown"])
        self.assertFalse(items[0]["xai"]["consistent"])
        items = xs.attach_freelancer_explanations([malformed], None, True)             # no profile at all
        self.assertFalse(items[0]["xai"]["show_breakdown"])
        with mock.patch.object(xs, "explain_client_to_freelancer", side_effect=RuntimeError("boom")):
            self.assertEqual(xs.attach_client_explanations([malformed], PROJECT, True), [{"match_score": 0.5, "xai": None}])
        with mock.patch.object(xs, "explain_freelancer_to_project", side_effect=RuntimeError("boom")):
            self.assertIsNone(xs.attach_freelancer_explanations([malformed], {}, True)[0]["xai"])


# =============================================================================
# 7. The real pages with a database (needs MongoDB; uses a TEST database)
# =============================================================================
class TestPagesWithExplanations(unittest.TestCase):
    TEST_DB = "freelance_match_test_phase11"
    PASSWORD = "Passw0rd1"
    BIO_MARKER = "uniquebiomarker987"

    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from config import Config
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - page tests skipped.")

        cls.Config = Config
        cls.real_db_name = Config.MONGO_DB_NAME
        assert cls.TEST_DB != cls.real_db_name and cls.TEST_DB.startswith("freelance_match_test")
        cls.client_db = dbm.get_client()

        from ml.preprocess_dataset import fingerprint_collection
        cls.fingerprint_collection = staticmethod(fingerprint_collection)
        cls.api_before = fingerprint_collection(cls.client_db[cls.real_db_name]["api_jobs"])    # real data, read-only

        cls.client_db.drop_database(cls.TEST_DB)             # our own temporary database only
        Config.MONGO_DB_NAME = cls.TEST_DB
        cls.db = dbm.get_db()
        assert cls.db.name == cls.TEST_DB
        cls._seed()
        cls.model_patch = mock.patch.object(rs, "_get_text_model", return_value=(cls.model, None))
        cls.model_patch.start()

        import app as app_module
        cls.app = app_module.app
        cls.app.config["CSRF_ENABLED"] = False      # Phase 14: these older tests post forms without a token (CSRF is tested in test_phase13_14)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "model_patch"):
            cls.model_patch.stop()
        if hasattr(cls, "Config"):
            cls.Config.MONGO_DB_NAME = cls.real_db_name
            assert cls.TEST_DB.startswith("freelance_match_test") and cls.TEST_DB != cls.real_db_name
            cls.client_db.drop_database(cls.TEST_DB)

    @classmethod
    def _seed(cls):
        from bson import ObjectId
        from services.auth_service import register_user
        from services.freelancer_service import update_freelancer_profile
        from services.project_service import create_project

        cls.client_a = register_user("Secret Client", "client@example.com", cls.PASSWORD, "CLIENT")
        cls.f1 = register_user("Fiona Full", "fiona@example.com", cls.PASSWORD, "FREELANCER")
        update_freelancer_profile(cls.f1, {"professional_title": "Python Backend Developer", "skills": "Python, Flask, MongoDB, REST API",
                                           "bio": f"I build REST APIs with Flask and MongoDB. {cls.BIO_MARKER}", "experience_years": "4",
                                           "hourly_rate": "25", "category": "Web Development"})
        cls.f2 = register_user("Sam Sparse", "sam@example.com", cls.PASSWORD, "FREELANCER")
        update_freelancer_profile(cls.f2, {"professional_title": "Python Developer", "skills": "Python, Flask",
                                           "bio": "I write Python and Flask services."})           # no experience / rate / category
        cls.p_hourly = create_project(cls.client_a, {"title": "Flask inventory API", "description": "Build a REST API with Flask and MongoDB.",
                                                     "required_skills": "Python, Flask, MongoDB, REST API", "budget": "30",
                                                     "budget_type": "HOURLY", "experience_level": "INTERMEDIATE", "category": "Web Development"})
        cls.p_fixed = create_project(cls.client_a, {"title": "Flask admin tool", "description": "A small Flask admin tool.",
                                                    "required_skills": "Python, Flask", "budget": "800", "budget_type": "FIXED"})

        description = ("Need a Python and Flask developer to build a REST API.Hourly Range: $20.00-$40.00Posted On: February 17, 2024 09:09 UTC"
                       "Category: Web DevelopmentSkills:Python, Flask, REST APISkills:Python, Flask, REST APICountry: Indiaclick to apply")
        api = {"_id": ObjectId(), "external_id": "https://example.com/flask-job", "source_url": "https://example.com/flask-job",
               "title": "Flask API developer needed", "description": description, "location": "India", "is_hourly": True,
               "hourly_low": 20.0, "hourly_high": 40.0, "budget": None, "published_date": "2024-02-17 09:09:54+00:00"}
        cls.db.api_jobs.insert_one(api)
        record = preprocess_job(api).record
        cls.db.ml_processed_jobs.insert_one(dict(record))
        vectorizer, matrix = fit_tfidf(CORPUS + [record["processed_text"]], _CONFIG)
        cls.model = TfidfModel(vectorizer=vectorizer, matrix=matrix, job_ids=[f"j{i}" for i in range(len(CORPUS))] + [str(api["_id"])],
                               metadata={"created_at": "2026-01-01T00:00:00+00:00"})

    def _login(self, email):
        client = self.app.test_client()
        self.assertEqual(client.post("/login", data={"email": email, "password": self.PASSWORD}).status_code, 302)
        return client

    def _client_page(self, project_id=None, query=""):
        return self._login("client@example.com").get(f"/client/projects/{project_id or self.p_hourly}/recommendations{query}")

    def _text(self, response):
        """The visible text of a page: tags removed, HTML entities decoded (&#39; -> '), spaces squeezed."""
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", response.get_data(as_text=True))))

    def test_client_page_shows_a_breakdown_that_matches_the_engine(self):
        from bson import ObjectId
        project = self.db.projects.find_one({"_id": ObjectId(self.p_hourly)})
        expected = rs.build_recommendations(project, store=False)["recommendations"]
        self.assertEqual(len(expected), 2)
        response = self._client_page()
        text = self._text(response)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(text.count("How was this score calculated?"), 2 + 1)
        for rec in expected:
            e = xs.explain_client_to_freelancer(rec, project, True)
            self.assertTrue(e["consistent"], e["problems"])
            self.assertIn(rec["name"], text)
            self.assertIn(f"{rec['match_percent']}%", text)
            self.assertIn(e["equation"], text)                                    # the numbers on the page are the engine's numbers
            for f in e["factors"]:
                self.assertIn(f["summary"], text)

    def test_missing_profile_information_is_stated_on_the_page(self):
        text = self._text(self._client_page())
        self.assertIn("Not compared: Experience, Budget", text)                 # Sam Sparse
        self.assertIn("Sam Sparse", text)
        self.assertIn("This freelancer has not entered an hourly rate.", text)
        self.assertIn("has not entered any years of experience", text)
        self.assertIn("normally 45%", text)

    def test_fixed_price_project_page_explains_the_skipped_factors(self):
        text = self._text(self._client_page(self.p_fixed))
        self.assertIn("fixed price ($800); a total price cannot be compared with an hourly rate.", text)
        self.assertIn("The project does not state an experience level.", text)

    def test_freelancer_pages_explain_projects_and_real_jobs(self):
        client = self._login("fiona@example.com")
        projects = self._text(client.get("/freelancer/recommendations"))
        self.assertIn("How was this score calculated?", projects)
        for label in ("Skills", "Text similarity", "Experience", "Budget", "Category"):
            self.assertIn(label, projects)
        self.assertIn("You list 4 of the 4 required skills: Python, Flask, MongoDB, REST API.", projects)
        self.assertIn("Flask inventory API", projects)
        self.assertIn("the project asks for intermediate level (about 2+ years). This meets the request.", projects)
        self.assertIn("The project's budget is a fixed price ($800)", projects)
        jobs = self._text(client.get("/freelancer/recommendations?source=jobs"))
        self.assertIn("Flask API developer needed", jobs)
        self.assertIn("Upwork postings in the dataset do not state an experience level.", jobs)
        self.assertIn("job posting's hourly range (up to $40/h)", jobs)

    def test_no_private_data_is_shown(self):
        pages = [self._client_page(), self._login("fiona@example.com").get("/freelancer/recommendations"),
                 self._login("fiona@example.com").get("/freelancer/recommendations?source=jobs")]
        for response in pages:
            html = response.get_data(as_text=True)
            for secret in ("@example.com", "password", "pbkdf2", "scrypt", "Secret Client", "client_id", "user_id", self.BIO_MARKER):
                self.assertNotIn(secret, html)

    def test_viewing_explanations_changes_nothing_in_the_database(self):
        names = ("users", "freelancers", "clients", "projects", "applications", "api_jobs", "ml_processed_jobs")
        counts = {c: self.db[c].count_documents({}) for c in names}
        collections = set(self.db.list_collection_names())
        client_page = self._login("client@example.com")
        client_page.get(f"/client/projects/{self.p_hourly}/recommendations")
        fl = self._login("fiona@example.com")
        fl.get("/freelancer/recommendations")
        fl.get("/freelancer/recommendations?source=jobs")
        self.assertEqual(counts, {c: self.db[c].count_documents({}) for c in names})
        self.assertLessEqual(set(self.db.list_collection_names()), collections | {"recommendations"})
        for doc in self.db.recommendations.find({}):                                # explanations are not stored
            self.assertFalse({"xai", "breakdown", "factors", "formula"} & set(doc))

    def test_zz_real_api_jobs_unchanged(self):
        after = self.fingerprint_collection(self.client_db[self.real_db_name]["api_jobs"])
        self.assertEqual(self.api_before, after)                                    # every field of every document identical
        self.assertEqual(after[0], EXPECTED_API_JOBS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
