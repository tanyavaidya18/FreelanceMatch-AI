"""
Phase 9 tests - client -> freelancer recommendations.

Run from the project root:

    python -m unittest test_phase9 -v

WHAT RUNS WHERE
---------------
* Most tests use small SAMPLE data and need NO MongoDB (scoring, ranking,
  explanations, privacy, "existing features still work").
* TestRoutesAndStorage needs MongoDB. It is skipped automatically otherwise.

SAFETY FOR YOUR REAL DATA
-------------------------
TestRoutesAndStorage never writes to your real `freelance_match` database.
It redirects the whole app to a throw-away database called
`freelance_match_test_phase9` (created and deleted by the test), and only
READS your real `api_jobs` to prove it is unchanged. The sample freelancers and
projects live only in that temporary database - they are test fixtures, not
platform data.
"""

import io
import itertools
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import services.recommendation_service as rs
from ml.model_utils import TfidfModel
from ml.tfidf_vectorizer import TfidfConfig, fit_tfidf
from services.recommendation_service import (
    WEIGHTS, calculate_budget_score, calculate_experience_score, calculate_match_score,
    calculate_skill_match, calculate_text_similarity, canonical_skill_map,
    generate_recommendation_explanation, rank_freelancers,
)

EXPECTED_API_JOBS = 53058

# ---------------------------------------------------------------------------
# Sample data (test fixtures only)
# ---------------------------------------------------------------------------
PROJECT = {
    "title": "Python Flask developer for REST API",
    "description": "I need a Python developer with Flask, MongoDB and REST API experience to build a backend service.",
    "required_skills": ["Python", "Flask", "MongoDB", "REST API"],
    "budget": 30.0, "budget_type": "HOURLY", "experience_level": "INTERMEDIATE",
}

CORPUS = [   # job-like text in Phase 7 "processed text" style, used to fit a small TF-IDF model
    "python flask api backend developer mongodb rest",
    "python django web developer rest api",
    "flask rest api developer python backend",
    "logo design branding illustrator graphic designer",
    "seo expert backlink google ranking",
    "video editor tiktok short form content",
    "react javascript frontend developer",
    "wordpress website developer elementor",
    "data entry virtual assistant spreadsheet",
    "machine learning python tensorflow engineer",
]
_CONFIG = TfidfConfig(max_features=1000, ngram_range=(1, 2), min_df=1, max_df=1.0, sublinear_tf=True)


def make_model():
    vectorizer, matrix = fit_tfidf(CORPUS, _CONFIG)
    return TfidfModel(vectorizer=vectorizer, matrix=matrix, job_ids=[f"j{i}" for i in range(len(CORPUS))],
                      metadata={"created_at": "2026-01-01T00:00:00+00:00"})


def freelancer(user_id="f1", name="Test Person", **fields):
    profile = {"user_id": user_id, "name": name, "professional_title": "", "bio": "", "skills": [],
               "experience_years": 0, "hourly_rate": None, "location": "", "availability": "",
               "category": "", "portfolio": []}
    profile.update(fields)
    return profile


PYTHON_DEV = freelancer("py", "Asha Python", professional_title="Python Backend Developer",
                        bio="I build REST APIs with Flask and MongoDB.",
                        skills=["Python", "Flask", "MongoDB", "REST API"], experience_years=4, hourly_rate=25)
LOGO_DESIGNER = freelancer("logo", "Dev Designer", professional_title="Logo Designer",
                           bio="Branding and logo design.", skills=["Photoshop", "Illustrator"],
                           experience_years=10, hourly_rate=10)


# =============================================================================
# 1-3. Skill matching
# =============================================================================
class TestSkillMatching(unittest.TestCase):
    def test_exact_skill_match(self):
        r = calculate_skill_match(PROJECT, PYTHON_DEV)
        self.assertEqual(r["score"], 1.0)
        self.assertEqual(r["matching_skills"], ["Python", "Flask", "MongoDB", "REST API"])
        self.assertEqual(r["missing_skills"], [])
        self.assertEqual(r["source"], "required_skills")

    def test_partial_skill_match(self):
        half = calculate_skill_match(PROJECT, freelancer(skills=["Python", "Flask"]))
        self.assertEqual(half["score"], 0.5)
        self.assertEqual(half["matching_skills"], ["Python", "Flask"])
        self.assertEqual(half["missing_skills"], ["MongoDB", "REST API"])
        self.assertAlmostEqual(calculate_skill_match(PROJECT, freelancer(skills=["Python", "Flask", "MongoDB"]))["score"], 0.75)

    def test_no_matching_skills(self):
        r = calculate_skill_match(PROJECT, freelancer(skills=["Photoshop", "Illustrator"]))
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(r["matching_skills"], [])
        self.assertEqual(len(r["missing_skills"]), 4)

    def test_spelling_variants_are_matched_with_the_skill_dictionary(self):
        project = {"required_skills": ["React", "Node.js", "PostgreSQL"]}
        r = calculate_skill_match(project, freelancer(skills=["ReactJS", "node js", "Postgres"]))
        self.assertEqual(r["score"], 1.0)

    def test_case_spaces_and_unknown_skills(self):
        self.assertEqual(calculate_skill_match({"required_skills": ["Data   Entry"]},
                                               freelancer(skills=["data entry"]))["score"], 1.0)
        self.assertEqual(canonical_skill_map(["  Python ", "python", "PYTHON"]), {"python": "Python"})

    def test_extra_freelancer_skills_are_not_penalised(self):
        extra = freelancer(skills=["Python", "Flask", "MongoDB", "REST API", "Docker", "AWS", "Photoshop"])
        self.assertEqual(calculate_skill_match(PROJECT, extra)["score"], 1.0)

    def test_skills_given_as_comma_string_are_accepted(self):
        self.assertEqual(calculate_skill_match(PROJECT, freelancer(skills="Python, Flask"))["score"], 0.5)

    def test_project_without_required_skills_uses_skills_found_in_its_description(self):
        project = {"title": "Backend work", "description": "Build an API using Python and Flask.", "required_skills": []}
        r = calculate_skill_match(project, freelancer(skills=["Python"]))
        self.assertEqual(r["source"], "description")
        self.assertEqual(r["required_total"], 2)
        self.assertEqual(r["score"], 0.5)

    def test_nothing_to_compare_gives_none_not_zero(self):
        project = {"title": "Help needed", "description": "Looking for a friendly assistant.", "required_skills": []}
        r = calculate_skill_match(project, freelancer(skills=["Python"]))
        self.assertIsNone(r["score"])
        self.assertEqual(r["required_total"], 0)

    def test_freelancer_with_no_skills_is_not_scored_zero(self):
        r = calculate_skill_match(PROJECT, freelancer(skills=[]))
        self.assertIsNone(r["score"])
        self.assertIsNone(r["freelancer_skills_source"])
        self.assertEqual(len(r["missing_skills"]), 4)
        # a bio that mentions no known skill does not help either
        self.assertIsNone(calculate_skill_match(PROJECT, freelancer(skills=[], bio="Experienced developer."))["score"])

    def test_listed_skills_take_priority_over_bio_mentions(self):
        r = calculate_skill_match(PROJECT, freelancer(skills=["Python"], bio="I also know Flask and MongoDB."))
        self.assertEqual(r["freelancer_skills_source"], "listed")
        self.assertEqual(r["matching_skills"], ["Python"])

    def test_skills_mentioned_in_the_bio_are_used_when_none_are_listed(self):
        r = calculate_skill_match(PROJECT, freelancer(skills=[], professional_title="Python Developer",
                                                      bio="I write Flask APIs with MongoDB."))
        self.assertEqual(r["freelancer_skills_source"], "profile_text")
        self.assertEqual(r["matching_skills"], ["Python", "Flask", "MongoDB"])
        self.assertEqual(r["score"], 0.75)
        self.assertEqual(r["missing_skills"], ["REST API"])

    def test_blank_skills_profile_cannot_tie_with_a_verified_perfect_match(self):
        """Regression for a weakness found while demonstrating Phase 9 (see README)."""
        blank = freelancer("blank", "Blank Skills", professional_title="Python Developer", skills=[],
                           bio="I write Python Flask APIs with MongoDB.", experience_years=5, hourly_rate=30)
        text = {"similarity": 0.6, "score": 1.0}
        perfect = calculate_match_score(PROJECT, PYTHON_DEV, text_result=text)["overall"]
        mentioned = calculate_match_score(PROJECT, blank, text_result=text)["overall"]
        self.assertEqual(perfect, 1.0)
        self.assertLess(mentioned, perfect)


# =============================================================================
# Experience and budget (optional fields)
# =============================================================================
class TestExperienceAndBudget(unittest.TestCase):
    def test_experience_levels(self):
        def score(level, years):
            return calculate_experience_score({"experience_level": level}, freelancer(experience_years=years))
        self.assertEqual(score("ENTRY", 1), 1.0)
        self.assertEqual(score("INTERMEDIATE", 4), 1.0)
        self.assertEqual(score("INTERMEDIATE", 1), 0.5)
        self.assertEqual(score("EXPERT", 2.5), 0.5)
        self.assertEqual(score("EXPERT", 20), 1.0)               # more experience is not penalised
        self.assertEqual(score("expert", 5), 1.0)                # case-insensitive

    def test_missing_experience_is_not_invented(self):
        for years in (None, 0, -3, "abc", float("nan"), True):
            self.assertIsNone(calculate_experience_score({"experience_level": "EXPERT"}, freelancer(experience_years=years)), years)
        self.assertIsNone(calculate_experience_score({}, freelancer(experience_years=5)))
        self.assertIsNone(calculate_experience_score({"experience_level": None}, freelancer(experience_years=5)))

    def test_budget_only_for_hourly_projects_with_both_amounts(self):
        def score(budget, rate, kind="HOURLY"):
            return calculate_budget_score({"budget": budget, "budget_type": kind}, freelancer(hourly_rate=rate))
        self.assertEqual(score(30, 25), 1.0)
        self.assertEqual(score(30, 30), 1.0)
        self.assertAlmostEqual(score(30, 45), 0.5)               # 50 % above budget
        self.assertEqual(score(30, 60), 0.0)                     # twice the budget
        self.assertEqual(score(30, 100), 0.0)
        self.assertEqual(score(30, 25, "hourly"), 1.0)

    def test_budget_is_skipped_when_units_are_not_comparable_or_missing(self):
        self.assertIsNone(calculate_budget_score({"budget": 500, "budget_type": "FIXED"}, freelancer(hourly_rate=25)))
        self.assertIsNone(calculate_budget_score({"budget": 30, "budget_type": None}, freelancer(hourly_rate=25)))
        self.assertIsNone(calculate_budget_score({"budget": None, "budget_type": "HOURLY"}, freelancer(hourly_rate=25)))
        self.assertIsNone(calculate_budget_score({"budget": 0, "budget_type": "HOURLY"}, freelancer(hourly_rate=25)))
        self.assertIsNone(calculate_budget_score({"budget": 30, "budget_type": "HOURLY"}, freelancer(hourly_rate=None)))
        self.assertIsNone(calculate_budget_score({"budget": 30, "budget_type": "HOURLY"}, freelancer(hourly_rate=0)))


# =============================================================================
# 4-5. Text similarity (re-uses the Phase 8 model)
# =============================================================================
class TestTextSimilarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_similar_project_and_profile_score_higher_than_unrelated(self):
        similar = calculate_text_similarity(PROJECT, PYTHON_DEV, self.model)
        unrelated = calculate_text_similarity(PROJECT, LOGO_DESIGNER, self.model)
        self.assertGreater(similar["similarity"], 0.3)
        self.assertEqual(unrelated["similarity"], 0.0)
        self.assertGreater(similar["similarity"], unrelated["similarity"])
        for r in (similar, unrelated):
            self.assertTrue(0.0 <= r["similarity"] <= 1.0 and 0.0 <= r["score"] <= 1.0)

    def test_score_is_the_similarity_scaled_and_capped(self):
        self.assertEqual(rs._text_result(0.8)["score"], 1.0)                 # >= 0.5 is a full text match
        self.assertAlmostEqual(rs._text_result(0.25)["score"], 0.5)
        self.assertEqual(rs._text_result(0.0)["score"], 0.0)

    def test_empty_descriptions_are_safe(self):
        empty_project = {"title": "", "description": None, "required_skills": []}
        self.assertEqual(calculate_text_similarity(empty_project, PYTHON_DEV, self.model), {"similarity": None, "score": None})
        self.assertEqual(calculate_text_similarity(PROJECT, freelancer(), self.model), {"similarity": None, "score": None})
        self.assertEqual(calculate_text_similarity({"title": "  ", "description": "   "}, freelancer(), self.model),
                         {"similarity": None, "score": None})

    def test_unknown_vocabulary_and_missing_model_are_safe(self):
        unknown = {"title": "zzzz qqqq", "description": "xyzabc wwwww", "required_skills": []}
        self.assertEqual(calculate_text_similarity(unknown, PYTHON_DEV, self.model)["similarity"], None)
        self.assertEqual(calculate_text_similarity(PROJECT, PYTHON_DEV, None)["similarity"], None)
        self.assertEqual(calculate_text_similarity(PROJECT, freelancer(bio="zzzz qqqq"), self.model)["similarity"], None)

    def test_batch_equals_single(self):
        people = [PYTHON_DEV, LOGO_DESIGNER, freelancer("x", bio="flask api developer")]
        batch = rs.batch_text_similarity(PROJECT, people, self.model)
        for person, result in zip(people, batch):
            self.assertEqual(result, calculate_text_similarity(PROJECT, person, self.model))


# =============================================================================
# 7. Combined score
# =============================================================================
class TestCombinedScore(unittest.TestCase):
    def test_weights_add_up_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
        self.assertEqual(set(WEIGHTS), {"skills", "text", "experience", "budget"})

    def test_overall_score_is_the_weighted_sum(self):
        person = freelancer(skills=["Python", "Flask", "MongoDB"], experience_years=4, hourly_rate=25)
        text = {"similarity": 0.35, "score": 0.7}
        m = calculate_match_score(PROJECT, person, text_result=text)
        expected = (WEIGHTS["skills"] * 0.75 + WEIGHTS["text"] * 0.7
                    + WEIGHTS["experience"] * 1.0 + WEIGHTS["budget"] * 1.0)
        self.assertAlmostEqual(m["overall"], expected, places=9)
        self.assertAlmostEqual(m["overall"], 0.7975, places=9)       # the worked example in the README
        self.assertAlmostEqual(sum(m["weights_used"].values()), 1.0)
        self.assertEqual(m["components_used"], ["skills", "text", "experience", "budget"])

    def test_perfect_candidate_scores_one(self):
        m = calculate_match_score(PROJECT, PYTHON_DEV, text_result={"similarity": 0.9, "score": 1.0})
        self.assertAlmostEqual(m["overall"], 1.0)

    def test_missing_optional_fields_rescale_instead_of_counting_as_zero(self):
        text = {"similarity": 0.35, "score": 0.7}
        full = calculate_match_score(PROJECT, freelancer(skills=["Python", "Flask", "MongoDB"],
                                                         experience_years=4, hourly_rate=25), text_result=text)
        sparse = calculate_match_score(PROJECT, freelancer(skills=["Python", "Flask", "MongoDB"]), text_result=text)
        self.assertEqual(sparse["components_used"], ["skills", "text"])
        self.assertAlmostEqual(sparse["overall"], (0.45 * 0.75 + 0.30 * 0.7) / 0.75)           # 0.73
        zero_filled = 0.45 * 0.75 + 0.30 * 0.7
        self.assertGreater(sparse["overall"], zero_filled)                                      # not punished for blanks
        self.assertAlmostEqual(sum(sparse["weights_used"].values()), 1.0)
        self.assertTrue(0.0 <= sparse["overall"] <= 1.0 and 0.0 <= full["overall"] <= 1.0)

    def test_fixed_budget_projects_leave_budget_out(self):
        project = {**PROJECT, "budget_type": "FIXED", "budget": 500}
        m = calculate_match_score(project, PYTHON_DEV, text_result={"similarity": 0.4, "score": 0.8})
        self.assertNotIn("budget", m["components_used"])
        self.assertIsNone(m["budget_score"])

    def test_without_a_text_model_the_other_signals_still_work(self):
        m = calculate_match_score(PROJECT, PYTHON_DEV, model=None)
        self.assertTrue(m["eligible"])
        self.assertNotIn("text", m["components_used"])
        self.assertAlmostEqual(m["overall"], 1.0)

    def test_overall_stays_between_0_and_1_for_all_combinations(self):
        for skills, exp, rate, sim in itertools.product(
                [[], ["Python"], ["Python", "Flask", "MongoDB", "REST API"]], [0, 1, 30], [None, 5, 500], [None, 0.0, 0.2, 5.0]):
            text = {"similarity": sim, "score": None if sim is None else min(1.0, sim / 0.5)}
            m = calculate_match_score(PROJECT, freelancer(skills=skills, experience_years=exp, hourly_rate=rate), text_result=text)
            if m["eligible"]:
                self.assertTrue(0.0 <= m["overall"] <= 1.0, (skills, exp, rate, sim))

    def test_unrelated_freelancer_is_not_recommended_just_because_rate_and_experience_fit(self):
        m = calculate_match_score(PROJECT, LOGO_DESIGNER, text_result={"similarity": 0.0, "score": 0.0})
        self.assertFalse(m["eligible"])
        self.assertIsNone(m["overall"])
        self.assertIn("no matching skills", m["exclusion_reason"])

    def test_profile_with_only_experience_and_rate_has_nothing_to_compare(self):
        m = calculate_match_score(PROJECT, freelancer(experience_years=6, hourly_rate=20), model=None)
        self.assertFalse(m["eligible"])
        self.assertIn("nothing to compare", m["exclusion_reason"])

    def test_text_only_match_is_allowed_when_similarity_is_meaningful(self):
        person = freelancer(bio="developer who builds web services", skills=[])    # no skills listed or mentioned
        m = calculate_match_score(PROJECT, person, text_result={"similarity": 0.3, "score": 0.6})
        self.assertTrue(m["eligible"])
        self.assertEqual(m["components_used"], ["text"])
        self.assertAlmostEqual(m["overall"], 0.6)


# =============================================================================
# 8-9. Ranking, top 5 / top 10, excluded profiles, privacy
# =============================================================================
def sample_freelancers(n=14):
    """n python-ish freelancers (all relevant) with different skill sets / experience."""
    skills = ["Python", "Flask", "MongoDB", "REST API"]
    return [freelancer(f"p{i:02d}", f"Person {i:02d}", professional_title="Backend Developer",
                       skills=skills[: (i % 4) + 1], experience_years=(i % 6) + 1,
                       hourly_rate=20 + i) for i in range(n)]


class TestRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.people = sample_freelancers(14) + [PYTHON_DEV, LOGO_DESIGNER, freelancer("empty", "Empty Profile")]
        cls.ranked, cls.excluded = rank_freelancers(PROJECT, cls.people, cls.model)

    def test_best_candidates_first_and_scores_sorted(self):
        scores = [r["match_score"] for r in self.ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([r["rank"] for r in self.ranked], list(range(1, len(self.ranked) + 1)))
        self.assertEqual(self.ranked[0]["match_score"], max(scores))
        # every candidate with all 4 skills + fitting experience/budget + strong text match is a perfect 1.0,
        # and the clearly perfect profile is among them
        perfect = {r["freelancer_id"] for r in self.ranked if r["match_score"] == 1.0}
        self.assertIn("py", perfect)
        self.assertEqual(self.ranked[0]["match_score"], 1.0)
        weaker = [r for r in self.ranked if len(r["matching_skills"]) < 4]
        self.assertTrue(all(r["match_score"] < 1.0 for r in weaker))               # fewer skills can never reach 100 %

    def test_equal_scores_are_ordered_by_skills_then_text_similarity_then_name(self):
        tied = [r for r in self.ranked if r["match_score"] == 1.0]
        self.assertGreaterEqual(len(tied), 2)                                      # several perfect fits do tie at 100 %
        keys = [(-len(r["matching_skills"]), -(r["text_similarity"] or 0.0), (r["name"] or "").lower()) for r in tied]
        self.assertEqual(keys, sorted(keys))

    def test_top5_and_top10_retrieval(self):
        self.assertGreaterEqual(len(self.ranked), 10)
        top5, top10 = self.ranked[:5], self.ranked[:10]
        self.assertEqual((len(top5), len(top10)), (5, 10))
        self.assertEqual(top5, top10[:5])
        self.assertEqual(rs.rank_freelancers(PROJECT, self.people[:3], self.model)[0][:5].__len__(), 3)   # fewer than 5 available

    def test_more_matching_skills_rank_higher_all_else_equal(self):
        same = dict(experience_years=4, hourly_rate=25, professional_title="Backend Developer")
        four = freelancer("four", "Four", skills=["Python", "Flask", "MongoDB", "REST API"], **same)
        two = freelancer("two", "Two", skills=["Python", "Flask"], **same)
        ranked, _ = rank_freelancers(PROJECT, [two, four], self.model)
        self.assertEqual([r["freelancer_id"] for r in ranked], ["four", "two"])

    def test_every_recommendation_has_the_required_information(self):
        for r in self.ranked:
            for key in ("freelancer_id", "name", "match_score", "match_percent", "matching_skills",
                        "missing_skills", "explanation", "components_used"):
                self.assertIn(key, r)
            self.assertTrue(r["explanation"])
            self.assertTrue(0.0 <= r["match_score"] <= 1.0)
            self.assertEqual(r["match_percent"], round(r["match_score"] * 100))

    def test_incomplete_and_irrelevant_profiles_are_excluded(self):
        ids = {r["freelancer_id"] for r in self.ranked}
        self.assertNotIn("empty", ids)
        self.assertNotIn("logo", ids)
        self.assertEqual(self.excluded, {"incomplete_profile": 1, "not_relevant": 1})

    def test_ranking_is_deterministic_and_independent_of_input_order(self):
        again, _ = rank_freelancers(PROJECT, list(reversed(self.people)), self.model)
        self.assertEqual([r["freelancer_id"] for r in again], [r["freelancer_id"] for r in self.ranked])

    def test_private_fields_never_leak_into_recommendations(self):
        person = freelancer("leak", "Leaky", skills=["Python"], email="secret@example.com",
                            password_hash="pbkdf2:secret-hash", bio="python flask")
        ranked, _ = rank_freelancers(PROJECT, [person], self.model)
        self.assertEqual(len(ranked), 1)
        flat = repr(ranked)
        for secret in ("secret@example.com", "pbkdf2:secret-hash", "password", "email"):
            self.assertNotIn(secret, flat)

    def test_works_without_a_text_model(self):
        ranked, _ = rank_freelancers(PROJECT, self.people, None)
        self.assertEqual(ranked[0]["freelancer_id"], "py")
        self.assertTrue(all("text" not in r["components_used"] for r in ranked))

    def test_no_candidates_gives_an_empty_result(self):
        self.assertEqual(rank_freelancers(PROJECT, [], self.model), ([], {"incomplete_profile": 0, "not_relevant": 0}))


# =============================================================================
# Explanations
# =============================================================================
class TestExplanation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_explanation_names_real_matching_and_missing_skills(self):
        person = freelancer(skills=["Python", "Flask"], experience_years=4, hourly_rate=25, bio="flask api developer")
        text = generate_recommendation_explanation(PROJECT, person, model=self.model)
        self.assertIn("Matches 2 of 4 required skills (Python, Flask)", text)
        self.assertIn("Not listed: MongoDB, REST API", text)
        self.assertIn("4 years of experience", text)
        self.assertIn("$25/h is within the project's hourly budget of $30/h", text)

    def test_over_budget_and_below_experience_are_stated_honestly(self):
        person = freelancer(skills=["Python"], experience_years=1, hourly_rate=45)
        text = generate_recommendation_explanation(PROJECT, person)
        self.assertIn("50% above", text)
        self.assertIn("1 year of experience, which is below", text)

    def test_nothing_is_mentioned_that_the_profile_does_not_contain(self):
        text = generate_recommendation_explanation(PROJECT, freelancer(skills=["Python"]))
        for word in ("year", "$", "budget", "similar"):
            self.assertNotIn(word, text)

    def test_text_similarity_is_mentioned_only_when_meaningful(self):
        mentioned = generate_recommendation_explanation(PROJECT, PYTHON_DEV, model=self.model)
        self.assertIn("Profile text is closely similar", mentioned)
        weak = rs.calculate_match_score(PROJECT, PYTHON_DEV, text_result={"similarity": 0.04, "score": 0.08})
        self.assertNotIn("similar to the project description", generate_recommendation_explanation(PROJECT, PYTHON_DEV, match=weak))

    def test_profile_without_skills_is_described_truthfully(self):
        text = generate_recommendation_explanation(PROJECT, freelancer(bio="developer who builds web services"), model=self.model)
        self.assertIn("does not list any skills", text)

    def test_skills_found_in_bio_are_labelled_as_such(self):
        person = freelancer(bio="I write Flask APIs with MongoDB.", professional_title="Python Developer")
        text = generate_recommendation_explanation(PROJECT, person)
        self.assertIn("mentioned in the profile text rather than listed as skills", text)
        self.assertIn("Not listed: REST API", text)


# =============================================================================
# Model loading never trains, and degrades safely
# =============================================================================
class TestModelLoading(unittest.TestCase):
    def test_missing_model_gives_warning_not_crash(self):
        import ml.model_utils as mu
        with tempfile.TemporaryDirectory() as empty_dir:
            with mock.patch.object(mu, "ARTIFACT_DIR", mu.Path(empty_dir)):
                model, warning = rs._get_text_model()
        self.assertIsNone(model)
        self.assertIn("train_model.py", warning)


# =============================================================================
# 12. Existing Phase 1-8 functionality remains intact
# =============================================================================
class TestExistingFeaturesStillWork(unittest.TestCase):
    @staticmethod
    def _run(module_name, class_names):
        module = __import__(module_name, fromlist=["x"])
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(getattr(module, n)) for n in class_names)
        return unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)

    def test_phase7_preprocessing_tests_still_pass(self):
        result = self._run("test_phase7", ["TestCleaning", "TestTokenizer", "TestDescriptionParsing",
                                           "TestSkillExtraction", "TestPreprocessJob"])
        self.assertGreater(result.testsRun, 0)
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)

    def test_phase8_similarity_tests_still_pass(self):
        result = self._run("ml.test_similarity", ["TestTfidfFitting", "TestCosineSimilarity", "TestModelStorage",
                                                  "TestRebuildLogic", "TestProfileText"])
        self.assertGreater(result.testsRun, 0)
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)

    def test_flask_app_auth_and_new_route_registration(self):
        import app as app_module
        flask_app = app_module.app
        self.assertTrue({"auth", "client", "freelancer", "admin", "projects", "freelancers", "jobs"} <= set(flask_app.blueprints))
        self.assertIn("client.project_recommendations", flask_app.view_functions)
        client = flask_app.test_client()
        for path in ("/", "/login", "/register"):
            self.assertEqual(client.get(path).status_code, 200, path)
        for path in ("/client/dashboard", "/freelancer/dashboard", "/admin/dashboard", "/client/projects",
                     "/client/projects/64b64b64b64b64b64b64b64b/recommendations"):
            response = client.get(path)                                   # anonymous -> sent to the login page
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"], path)


# =============================================================================
# 10-11. Authorization + MongoDB storage (needs MongoDB; uses a TEST database)
# =============================================================================
class TestRoutesAndStorage(unittest.TestCase):
    TEST_DB = "freelance_match_test_phase9"
    PASSWORD = "Passw0rd1"

    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from config import Config
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - route/storage tests skipped.")

        cls.Config = Config
        cls.real_db_name = Config.MONGO_DB_NAME
        assert cls.TEST_DB != cls.real_db_name and cls.TEST_DB.startswith("freelance_match_test")
        cls.client_db = dbm.get_client()

        from ml.preprocess_dataset import fingerprint_collection
        cls.fingerprint_collection = staticmethod(fingerprint_collection)
        cls.api_before = fingerprint_collection(cls.client_db[cls.real_db_name]["api_jobs"])   # read-only

        cls.client_db.drop_database(cls.TEST_DB)             # our own temporary database only
        Config.MONGO_DB_NAME = cls.TEST_DB                   # every service now uses the test database
        cls.db = dbm.get_db()
        assert cls.db.name == cls.TEST_DB

        cls.model_patch = mock.patch.object(rs, "_get_text_model", return_value=(make_model(), None))
        cls.model_patch.start()
        cls._seed()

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

    # ---- fixtures (created only inside the temporary database) --------------
    @classmethod
    def _seed(cls):
        from datetime import datetime, timezone
        from bson import ObjectId
        from services.auth_service import register_user
        from services.freelancer_service import update_freelancer_profile
        from services.project_service import create_project
        from utils.security import hash_password

        cls.emails = {}
        def user(name, email, role):
            cls.emails[name] = email
            return register_user(name, email, cls.PASSWORD, role)

        cls.client_a = user("Client A", "client.a@example.com", "CLIENT")
        cls.client_b = user("Client B", "client.b@example.com", "CLIENT")
        skills = ["Python", "Flask", "MongoDB", "REST API"]
        cls.freelancer_ids = []
        for i in range(12):                                   # 12 relevant freelancers -> 2 pages of 10
            uid = user(f"Fiona {i:02d}", f"fiona{i:02d}@example.com", "FREELANCER")
            update_freelancer_profile(uid, {
                "professional_title": "Backend Developer", "bio": "I build web APIs.",
                "skills": ", ".join(skills[: (i % 4) + 1]), "experience_years": str((i % 6) + 1),
                "hourly_rate": str(20 + i), "location": "India"})
            cls.freelancer_ids.append(uid)
        cls.designer_id = user("Dana Designer", "dana@example.com", "FREELANCER")
        update_freelancer_profile(cls.designer_id, {"professional_title": "Logo Designer",
                                                    "skills": "Photoshop, Illustrator", "bio": "Branding and logos."})
        cls.empty_id = user("Eli Empty", "eli@example.com", "FREELANCER")      # registered, profile never filled in
        cls.db.freelancers.insert_one({"user_id": ObjectId(), "skills": ["Python", "Flask"],   # orphan: no user account
                                       "professional_title": "Ghost Developer"})
        cls.db.users.insert_one({"name": "Root Admin", "email": "admin@example.com",
                                 "password_hash": hash_password(cls.PASSWORD), "role": "ADMIN",
                                 "created_at": datetime.now(timezone.utc), "updated_at": datetime.now(timezone.utc)})

        form_a = {"title": PROJECT["title"], "description": PROJECT["description"],
                  "required_skills": "Python, Flask, MongoDB, REST API", "budget": "30",
                  "budget_type": "HOURLY", "experience_level": "INTERMEDIATE", "category": "Web Development"}
        cls.project_a = create_project(cls.client_a, form_a)
        cls.project_b = create_project(cls.client_b, {**form_a, "title": "Client B's own project"})

    def _login(self, email):
        client = self.app.test_client()
        response = client.post("/login", data={"email": email, "password": self.PASSWORD})
        self.assertEqual(response.status_code, 302, f"login failed for {email}")
        return client

    def _url(self, project_id=None):
        return f"/client/projects/{project_id or self.project_a}/recommendations"

    def _stored(self, project_id=None):
        from bson import ObjectId
        return list(self.db.recommendations.find({"project_id": ObjectId(project_id or self.project_a)}))

    # ---- authorization (requirement 10) --------------------------------------
    def test_owner_can_view_their_recommendations(self):
        response = self._login(self.emails["Client A"]).get(self._url())
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Recommended Freelancers", html)
        self.assertIn("Fiona", html)
        self.assertIn("Why this match", html)
        self.assertIn("View Profile", html)
        self.assertNotIn("Dana Designer", html)                        # unrelated profile not recommended
        self.assertNotIn("Eli Empty", html)                            # incomplete profile excluded
        self.assertNotIn("Ghost Developer", html)                      # orphan profile excluded

    def test_page_does_not_expose_private_information(self):
        html = self._login(self.emails["Client A"]).get(self._url()).get_data(as_text=True)
        for secret in ("@example.com", "password", "pbkdf2", "scrypt", "user_id"):
            self.assertNotIn(secret, html)

    def test_another_client_cannot_access_it_and_nothing_is_stored(self):
        before = self.db.recommendations.count_documents({})
        response = self._login(self.emails["Client B"]).get(self._url(self.project_a))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.db.recommendations.count_documents({}), before)
        self.assertEqual(self._login(self.emails["Client A"]).get(self._url(self.project_b)).status_code, 403)

    def test_each_client_can_view_their_own_project_only(self):
        self.assertEqual(self._login(self.emails["Client B"]).get(self._url(self.project_b)).status_code, 200)

    def test_freelancers_and_anonymous_users_are_blocked(self):
        self.assertEqual(self._login("fiona00@example.com").get(self._url()).status_code, 403)
        anonymous = self.app.test_client().get(self._url())
        self.assertEqual(anonymous.status_code, 302)
        self.assertIn("/login", anonymous.headers["Location"])

    def test_admin_can_access(self):
        self.assertEqual(self._login("admin@example.com").get(self._url()).status_code, 200)

    def test_invalid_and_unknown_project_ids_give_404(self):
        client = self._login(self.emails["Client A"])
        self.assertEqual(client.get(self._url("not-an-object-id")).status_code, 404)
        self.assertEqual(client.get(self._url("64b64b64b64b64b64b64b64b")).status_code, 404)

    # ---- storage (requirement 11) ----------------------------------------------
    def test_recommendations_are_stored_correctly(self):
        self._login(self.emails["Client A"]).get(self._url())
        stored = self._stored()
        self.assertEqual(len(stored), 12)                              # the 12 relevant freelancers
        self.assertEqual(len({d["freelancer_id"] for d in stored}), 12)            # no duplicates
        known = {__import__("bson").ObjectId(i) for i in self.freelancer_ids}
        for doc in stored:
            self.assertIn(doc["freelancer_id"], known)
            self.assertTrue(0.0 <= doc["match_score"] <= 1.0)
            for field in ("matching_skills", "missing_skills", "explanation", "created_at", "generated_at",
                          "algorithm_version", "weights", "text_similarity", "components_used"):
                self.assertIn(field, doc)
            self.assertTrue(doc["explanation"])
        self.assertEqual(stored[0]["algorithm_version"], rs.ALGORITHM_VERSION)
        self.assertTrue(all(d["recommendation_type"] == "client_to_freelancer" for d in stored))
        self.assertEqual(stored[0]["model_info"]["tfidf_documents"], len(CORPUS))

    def test_viewing_again_updates_instead_of_duplicating(self):
        client = self._login(self.emails["Client A"])
        client.get(self._url())
        first = {d["freelancer_id"]: d for d in self._stored()}
        client.get(self._url())
        client.get(self._url())
        second = {d["freelancer_id"]: d for d in self._stored()}
        self.assertEqual(set(first), set(second))
        self.assertEqual(len(self._stored()), len(second))
        for fid in first:
            self.assertEqual(first[fid]["created_at"], second[fid]["created_at"])     # original timestamp kept
            self.assertEqual(first[fid]["match_score"], second[fid]["match_score"])
            self.assertGreaterEqual(second[fid]["generated_at"], first[fid]["generated_at"])

    def test_unique_index_prevents_duplicate_pairs(self):
        from bson import ObjectId
        from pymongo.errors import DuplicateKeyError
        self._login(self.emails["Client A"]).get(self._url())
        existing = self._stored()[0]
        with self.assertRaises(DuplicateKeyError):
            self.db.recommendations.insert_one({"recommendation_type": "client_to_freelancer",
                                                "project_id": existing["project_id"],
                                                "freelancer_id": existing["freelancer_id"]})

    def test_stored_results_follow_profile_changes(self):
        from bson import ObjectId
        from services.freelancer_service import update_freelancer_profile
        client = self._login(self.emails["Client A"])
        client.get(self._url())
        target = self.freelancer_ids[0]
        self.assertIn(ObjectId(target), {d["freelancer_id"] for d in self._stored()})
        try:
            update_freelancer_profile(target, {"professional_title": "Logo Designer", "skills": "Photoshop",
                                               "bio": "Branding only."})
            html = client.get(self._url()).get_data(as_text=True)
            self.assertNotIn(ObjectId(target), {d["freelancer_id"] for d in self._stored()})   # stale entry removed
            self.assertNotIn("Fiona 00", html)
            self.assertEqual(len(self._stored()), 11)
        finally:
            update_freelancer_profile(target, {"professional_title": "Backend Developer", "bio": "I build web APIs.",
                                               "skills": "Python", "experience_years": "1", "hourly_rate": "20",
                                               "location": "India"})

    def test_pagination(self):
        client = self._login(self.emails["Client A"])
        page1 = client.get(self._url()).get_data(as_text=True)
        page2 = client.get(self._url() + "?page=2").get_data(as_text=True)
        self.assertEqual(page1.count('class="fm-rec-card"'), 10)
        self.assertEqual(page2.count('class="fm-rec-card"'), 2)
        far = client.get(self._url() + "?page=999")
        self.assertEqual(far.status_code, 200)                         # out-of-range page is clamped
        self.assertEqual(far.get_data(as_text=True).count('class="fm-rec-card"'), 2)
        self.assertEqual(client.get(self._url() + "?page=abc").status_code, 200)

    def test_page_still_works_when_the_text_model_is_missing(self):
        warning = "Text similarity is switched off because the TF-IDF model has not been trained yet"
        with mock.patch.object(rs, "_get_text_model", return_value=(None, warning)):
            response = self._login(self.emails["Client A"]).get(self._url())
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("switched off", html)
        self.assertIn("Fiona", html)

    def test_other_collections_are_untouched_by_viewing(self):
        counts = {c: self.db[c].count_documents({}) for c in ("users", "freelancers", "clients", "projects", "applications")}
        client = self._login(self.emails["Client A"])
        client.get(self._url())
        client.get(self._url() + "?page=2")
        self.assertEqual(counts, {c: self.db[c].count_documents({}) for c in counts})

    def test_zz_api_jobs_unchanged(self):
        after = self.fingerprint_collection(self.client_db[self.real_db_name]["api_jobs"])
        self.assertEqual(self.api_before, after)                       # every field of every document identical
        self.assertEqual(after[0], EXPECTED_API_JOBS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
