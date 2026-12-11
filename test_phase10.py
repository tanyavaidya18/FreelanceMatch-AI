"""
Phase 10 tests - freelancer -> project recommendations.

Run from the project root:

    python -m unittest test_phase10 -v

WHAT RUNS WHERE
---------------
* Most tests use small SAMPLE data and need NO MongoDB (scoring, ranking, explanations,
  privacy, real-job scoring, "existing features still work").
* TestRoutesAndStorage needs MongoDB. It is skipped automatically otherwise.

SAFETY FOR YOUR REAL DATA
-------------------------
TestRoutesAndStorage never writes to your real `freelance_match` database. It redirects the
whole app to a throw-away database called `freelance_match_test_phase10` (created and deleted
by the test) and only READS your real `api_jobs` to prove it is unchanged. The sample
freelancers, projects and job postings live only in that temporary database - they are test
fixtures, not platform data.
"""

import io
import itertools
import tempfile
import unittest
from unittest import mock

import services.freelancer_recommendation_service as fs
import services.recommendation_service as rs
from ml.model_utils import TfidfModel
from ml.preprocessing import preprocess_job
from ml.tfidf_vectorizer import fit_tfidf
from services.freelancer_recommendation_service import (
    WEIGHTS, calculate_category_score, calculate_project_match_score, calculate_project_skill_match,
    calculate_project_text_similarity, generate_project_recommendation_explanation, rank_projects,
)
from test_phase9 import CORPUS, _CONFIG, freelancer as make_freelancer, make_model

EXPECTED_API_JOBS = 53058

# ---------------------------------------------------------------------------
# Sample data (test fixtures only)
# ---------------------------------------------------------------------------
# The profile from the Phase 10 spec: Python/Flask/MongoDB/REST API, 2 years, Web Development.
# (Rates are USD per hour, as everywhere in the platform - no currency conversion is done.)
ME = make_freelancer("me", "Test Freelancer", professional_title="Python Backend Developer",
                     bio="I build REST APIs with Flask and MongoDB.",
                     skills=["Python", "Flask", "MongoDB", "REST API"],
                     experience_years=2, hourly_rate=25, category="Web Development")


def project(pid="p1", **fields):
    doc = {"_id": pid, "title": "Flask REST API backend", "description": "Build a REST API with Flask and MongoDB.",
           "required_skills": ["Python", "Flask", "MongoDB", "REST API"], "budget": 30.0, "budget_type": "HOURLY",
           "experience_level": "INTERMEDIATE", "category": "Web Development", "location": "India",
           "status": "OPEN"}
    doc.update(fields)
    return doc


P_FLASK = project("flask")
P_PARTIAL = project("partial", title="Django web app", description="A Django and PostgreSQL web application.",
                    required_skills=["Python", "Django", "PostgreSQL", "REST API"])
P_LOGO = project("logo", title="Logo for my bakery", description="I need a logo and branding.",
                 required_skills=["Logo Design", "Illustrator"], category="Graphic Design", budget_type="FIXED", budget=200)
P_CLOSED = project("closed", status="CLOSED")


# =============================================================================
# 1-3. Skill matching (re-used from Phase 9, seen from the freelancer's side)
# =============================================================================
class TestSkillMatching(unittest.TestCase):
    def test_exact_skill_match(self):
        r = calculate_project_skill_match(ME, P_FLASK)
        self.assertEqual(r["score"], 1.0)
        self.assertEqual(r["matching_skills"], ["Python", "Flask", "MongoDB", "REST API"])
        self.assertEqual(r["missing_skills"], [])

    def test_partial_skill_match(self):
        r = calculate_project_skill_match(ME, P_PARTIAL)
        self.assertEqual(r["score"], 0.5)
        self.assertEqual(r["matching_skills"], ["Python", "REST API"])
        self.assertEqual(r["missing_skills"], ["Django", "PostgreSQL"])

    def test_no_matching_skills(self):
        r = calculate_project_skill_match(ME, P_LOGO)
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(r["matching_skills"], [])
        self.assertEqual(len(r["missing_skills"]), 2)

    def test_spelling_variants_match(self):
        person = make_freelancer(skills=["ReactJS", "node js", "Postgres"])
        r = calculate_project_skill_match(person, {"required_skills": ["React", "Node.js", "PostgreSQL"]})
        self.assertEqual(r["score"], 1.0)

    def test_freelancer_with_no_skills_is_handled_safely(self):
        none_listed = calculate_project_skill_match(make_freelancer(skills=[]), P_FLASK)
        self.assertIsNone(none_listed["score"])                                  # left out, not zero
        mentioned = calculate_project_skill_match(
            make_freelancer(skills=[], bio="I write Python and Flask services."), P_FLASK)
        self.assertEqual(mentioned["freelancer_skills_source"], "profile_text")
        self.assertEqual(mentioned["score"], 0.5)

    def test_project_without_required_skills_uses_its_description(self):
        r = calculate_project_skill_match(ME, project(required_skills=[], description="We use Python and Flask."))
        self.assertEqual(r["source"], "description")
        self.assertEqual(r["score"], 1.0)


# =============================================================================
# 4-5. Text similarity (re-uses the Phase 8 model)
# =============================================================================
class TestTextSimilarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_similar_freelancer_and_project_score_higher_than_unrelated(self):
        similar = calculate_project_text_similarity(ME, P_FLASK, self.model)
        unrelated = calculate_project_text_similarity(ME, P_LOGO, self.model)
        self.assertGreater(similar["similarity"], 0.3)
        self.assertEqual(unrelated["similarity"], 0.0)
        for r in (similar, unrelated):
            self.assertTrue(0.0 <= r["similarity"] <= 1.0 and 0.0 <= r["score"] <= 1.0)

    def test_empty_descriptions_and_profiles_are_safe(self):
        empty_project = project(title="", description=None, required_skills=[])
        self.assertEqual(calculate_project_text_similarity(ME, empty_project, self.model), {"similarity": None, "score": None})
        self.assertEqual(calculate_project_text_similarity(make_freelancer(), P_FLASK, self.model), {"similarity": None, "score": None})
        self.assertEqual(calculate_project_text_similarity(ME, project(title="  ", description="   ", required_skills=[]), self.model),
                         {"similarity": None, "score": None})

    def test_unknown_vocabulary_and_missing_model_are_safe(self):
        unknown = project(title="zzzz qqqq", description="xyzabc wwwww", required_skills=[])
        self.assertIsNone(calculate_project_text_similarity(ME, unknown, self.model)["similarity"])
        self.assertIsNone(calculate_project_text_similarity(make_freelancer(bio="zzzz qqqq"), P_FLASK, self.model)["similarity"])
        self.assertIsNone(calculate_project_text_similarity(ME, P_FLASK, None)["similarity"])

    def test_batch_equals_single_queries(self):
        projects = [P_FLASK, P_PARTIAL, P_LOGO, project("x", title="", description="", required_skills=[])]
        batch = fs.batch_project_text_similarity(ME, projects, self.model)
        for proj, result in zip(projects, batch):
            self.assertEqual(result, calculate_project_text_similarity(ME, proj, self.model))


# =============================================================================
# 6-9. Optional fields: experience, hourly budget, fixed price, category
# =============================================================================
class TestExperienceBudgetCategory(unittest.TestCase):
    def test_experience_matching(self):
        def score(level, years):
            return rs.calculate_experience_score({"experience_level": level}, make_freelancer(experience_years=years))
        self.assertEqual(score("INTERMEDIATE", 2), 1.0)           # the spec's 2-year freelancer meets Intermediate
        self.assertAlmostEqual(score("EXPERT", 2), 0.4)           # 2 of 5 years
        self.assertEqual(score("ENTRY", 2), 1.0)
        self.assertIsNone(score("EXPERT", 0))                     # 0 = registration default = not provided
        self.assertIsNone(score(None, 5))                         # project states no level -> nothing to compare

    def test_hourly_budget_compatibility(self):
        def score(budget, rate):
            return rs.calculate_budget_score({"budget": budget, "budget_type": "HOURLY"}, make_freelancer(hourly_rate=rate))
        self.assertEqual(score(30, 25), 1.0)
        self.assertEqual(score(30, 30), 1.0)
        self.assertAlmostEqual(score(30, 45), 0.5)
        self.assertEqual(score(30, 80), 0.0)

    def test_fixed_price_budget_is_never_compared_with_an_hourly_rate(self):
        fixed = project(budget_type="FIXED", budget=500)
        self.assertIsNone(rs.calculate_budget_score(fixed, ME))
        match = calculate_project_match_score(ME, fixed, text_result={"similarity": 0.4, "score": 0.8})
        self.assertNotIn("budget", match["components_used"])
        self.assertIsNone(match["budget_score"])

    def test_missing_budget_information_is_safe(self):
        for proj in (project(budget=None), project(budget=0), project(budget_type=None)):
            self.assertIsNone(rs.calculate_budget_score(proj, ME))
        self.assertIsNone(rs.calculate_budget_score(P_FLASK, make_freelancer(hourly_rate=None)))

    def test_category_matching(self):
        def score(mine, theirs):
            return calculate_category_score(make_freelancer(category=mine), {"category": theirs})
        self.assertEqual(score("Web Development", "web  development"), 1.0)            # case / spaces ignored
        self.assertAlmostEqual(score("Web Development", "Back-End Development"), 1 / 3)  # shares one word
        self.assertEqual(score("Web Development", "Graphic Design"), 0.0)
        self.assertIsNone(score("", "Web Development"))                                 # blank -> unavailable, not 0
        self.assertIsNone(score("Web Development", None))

    def test_missing_optional_profile_fields_never_count_as_zero(self):
        bare = make_freelancer(skills=["Python", "Flask", "MongoDB"])                    # no experience, rate, category
        text = {"similarity": 0.35, "score": 0.7}
        m = calculate_project_match_score(bare, P_FLASK, text_result=text)
        self.assertEqual(m["components_used"], ["skills", "text"])
        self.assertAlmostEqual(m["overall"], (0.45 * 0.75 + 0.30 * 0.7) / 0.75)           # re-scaled
        self.assertGreater(m["overall"], 0.45 * 0.75 + 0.30 * 0.7)                        # not punished for blanks


# =============================================================================
# Combined score
# =============================================================================
class TestCombinedScore(unittest.TestCase):
    def test_weights(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
        self.assertEqual(set(WEIGHTS), {"skills", "text", "experience", "budget", "category"})

    def test_five_signal_worked_example(self):
        """The example in the README: 3 of 4 skills, text cosine 0.35, experience & budget fit, related category."""
        project_ = project(required_skills=["Python", "Flask", "MongoDB", "Django"], category="Back-End Development")
        person = make_freelancer(skills=["Python", "Flask", "MongoDB"], experience_years=2, hourly_rate=25,
                                 category="Web Development")
        m = calculate_project_match_score(person, project_, text_result={"similarity": 0.35, "score": 0.7})
        expected = 0.45 * 0.75 + 0.30 * 0.7 + 0.10 * 1.0 + 0.10 * 1.0 + 0.05 * (1 / 3)
        self.assertAlmostEqual(m["overall"], expected, places=9)
        self.assertAlmostEqual(m["overall"], 0.7641666667, places=9)                       # 76 %
        self.assertAlmostEqual(sum(m["weights_used"].values()), 1.0)
        self.assertEqual(m["components_used"], ["skills", "text", "experience", "budget", "category"])

    def test_perfect_match_is_one(self):
        m = calculate_project_match_score(ME, P_FLASK, text_result={"similarity": 0.9, "score": 1.0})
        self.assertAlmostEqual(m["overall"], 1.0)

    def test_without_a_text_model_other_signals_still_work(self):
        m = calculate_project_match_score(ME, P_FLASK, model=None)
        self.assertTrue(m["eligible"])
        self.assertNotIn("text", m["components_used"])

    def test_score_always_between_0_and_1(self):
        for skills, years, rate, sim, cat in itertools.product(
                [[], ["Python"], ["Python", "Flask", "MongoDB", "REST API"]], [0, 1, 30], [None, 5, 500],
                [None, 0.0, 0.2, 5.0], ["", "Web Development", "Graphic Design"]):
            person = make_freelancer(skills=skills, experience_years=years, hourly_rate=rate, category=cat)
            text = {"similarity": sim, "score": None if sim is None else min(1.0, sim / 0.5)}
            m = calculate_project_match_score(person, P_FLASK, text_result=text)
            if m["eligible"]:
                self.assertTrue(0.0 <= m["overall"] <= 1.0, (skills, years, rate, sim, cat))

    def test_unrelated_project_is_not_recommended_even_if_everything_else_fits(self):
        project_ = project(title="Logo", description="Logo design.", required_skills=["Logo Design"],
                           category="Web Development", budget=30, budget_type="HOURLY", experience_level="ENTRY")
        m = calculate_project_match_score(ME, project_, text_result={"similarity": 0.0, "score": 0.0})
        self.assertFalse(m["eligible"])                         # same category + rate fits + experience fits...
        self.assertIn("no matching skills", m["exclusion_reason"])

    def test_nothing_to_compare_is_not_eligible(self):
        m = calculate_project_match_score(make_freelancer(experience_years=5, hourly_rate=20, category="Web Development"),
                                          P_FLASK, model=None)
        self.assertFalse(m["eligible"])

    def test_shared_helpers(self):
        overall, used = rs.combine_scores({"a": 1.0, "b": None, "c": 0.5}, {"a": 0.6, "b": 0.3, "c": 0.1})
        self.assertAlmostEqual(overall, (0.6 * 1.0 + 0.1 * 0.5) / 0.7)
        self.assertAlmostEqual(sum(used.values()), 1.0)
        self.assertEqual(rs.combine_scores({"a": None}, {"a": 1.0}), (None, {}))


# =============================================================================
# 10-12. Ranking: top 5 / top 10, closed projects, privacy
# =============================================================================
def sample_projects(n=14):
    """n OPEN python-ish projects (all relevant) needing different numbers of my skills."""
    skills = ["Python", "Flask", "MongoDB", "REST API"]
    return [project(f"p{i:02d}", title=f"Backend project {i:02d}", required_skills=skills[: (i % 4) + 1] + ["Django"] * (i % 2),
                    budget=20 + i, experience_level=["ENTRY", "INTERMEDIATE", "EXPERT"][i % 3]) for i in range(n)]


class TestRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.projects = sample_projects(14) + [P_FLASK, P_LOGO, P_CLOSED]
        cls.ranked, cls.excluded = rank_projects(ME, cls.projects, cls.model)

    def test_ranked_best_first_with_consecutive_ranks(self):
        scores = [r["match_score"] for r in self.ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([r["rank"] for r in self.ranked], list(range(1, len(self.ranked) + 1)))
        self.assertEqual(self.ranked[0]["match_score"], max(scores))
        self.assertIn(self.ranked[0]["project_id"], {"flask"} | {f"p{i:02d}" for i in range(14)})

    def test_top5_and_top10_retrieval(self):
        self.assertGreaterEqual(len(self.ranked), 10)
        self.assertEqual((len(self.ranked[:5]), len(self.ranked[:10])), (5, 10))
        self.assertEqual(self.ranked[:5], self.ranked[:10][:5])
        few, _ = rank_projects(ME, [P_FLASK, P_PARTIAL], self.model)
        self.assertEqual(len(few[:5]), 2)                                   # fewer than 5 available

    def test_projects_matching_more_skills_rank_higher(self):
        three = project("three", required_skills=["Python", "Flask", "MongoDB"])
        one = project("one", required_skills=["Python", "Django", "Celery"])
        ranked, _ = rank_projects(ME, [one, three], self.model)
        self.assertEqual([r["project_id"] for r in ranked], ["three", "one"])

    def test_closed_projects_are_excluded(self):
        ids = {r["project_id"] for r in self.ranked}
        self.assertNotIn("closed", ids)
        self.assertEqual(self.excluded["not_open"], 1)
        for status in ("CLOSED", "closed", "IN_PROGRESS"):
            ranked, ex = rank_projects(ME, [project("x", status=status)], self.model)
            self.assertEqual((ranked, ex["not_open"]), ([], 1), status)
        self.assertEqual(len(rank_projects(ME, [project("y", status=None)], self.model)[0]), 1)   # no status = open

    def test_irrelevant_projects_are_excluded(self):
        self.assertNotIn("logo", {r["project_id"] for r in self.ranked})
        self.assertEqual(self.excluded["not_relevant"], 1)

    def test_freelancer_with_an_empty_profile_gets_nothing(self):
        ranked, _ = rank_projects(make_freelancer(), self.projects, self.model)
        self.assertEqual(ranked, [])
        self.assertFalse(fs.profile_is_ready(make_freelancer()))
        self.assertFalse(fs.profile_is_ready(None))
        self.assertTrue(fs.profile_is_ready(ME))

    def test_every_recommendation_has_the_required_information(self):
        for r in self.ranked:
            for key in ("project_id", "title", "summary", "required_skills", "match_score", "match_percent",
                        "matching_skills", "missing_skills", "explanation", "components_used"):
                self.assertIn(key, r)
            self.assertTrue(r["explanation"])
            self.assertTrue(0.0 <= r["match_score"] <= 1.0)
            self.assertEqual(r["match_percent"], round(r["match_score"] * 100))

    def test_deterministic_and_independent_of_input_order(self):
        again, _ = rank_projects(ME, list(reversed(self.projects)), self.model)
        self.assertEqual([r["project_id"] for r in again], [r["project_id"] for r in self.ranked])

    def test_client_information_never_leaks(self):
        proj = project("leak", client_id="CLIENT-SECRET-ID", client_email="boss@example.com",
                       client_name="Secret Client Ltd", company_name="Secret Co")
        ranked, _ = rank_projects(ME, [proj], self.model)
        self.assertEqual(len(ranked), 1)
        flat = repr(ranked)
        for secret in ("CLIENT-SECRET-ID", "boss@example.com", "Secret Client", "Secret Co", "client"):
            self.assertNotIn(secret, flat)
        self.assertNotIn("client_id", fs._PROJECT_FIELDS)                  # the database query never loads it

    def test_works_without_a_text_model(self):
        ranked, _ = rank_projects(ME, self.projects, None)
        self.assertTrue(ranked)
        self.assertTrue(all("text" not in r["components_used"] for r in ranked))

    def test_summary_is_short_and_cut_at_a_word(self):
        long_text = "word " * 200
        summary = fs.summarize(long_text)
        self.assertLessEqual(len(summary), fs.SUMMARY_CHARS + 1)
        self.assertTrue(summary.endswith("…"))
        self.assertEqual(fs.summarize("short text"), "short text")
        self.assertEqual(fs.summarize(None), "")


# =============================================================================
# Explanations (second person, facts only)
# =============================================================================
class TestExplanation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_explanation_states_real_facts(self):
        text = generate_project_recommendation_explanation(ME, P_PARTIAL, model=self.model)
        self.assertIn("You match 2 of 4 required skills (Python, REST API)", text)
        self.assertIn("Missing from your profile: Django, PostgreSQL", text)
        self.assertIn("You have 2 years of experience, which meets what the project asks for (intermediate level, about 2+ years)", text)
        self.assertIn("Your rate of $25/h is within the project's hourly budget of $30/h", text)
        self.assertIn("Same category as yours (Web Development)", text)

    def test_below_experience_over_budget_and_other_category_are_stated(self):
        proj = project(experience_level="EXPERT", budget=10, category="Graphic Design")
        text = generate_project_recommendation_explanation(ME, proj)
        self.assertIn("which is below what the project asks for (expert level, about 5+ years)", text)
        self.assertIn("150% above", text)
        self.assertIn("Different category (Graphic Design vs your Web Development)", text)

    def test_nothing_is_mentioned_that_the_profile_lacks(self):
        bare = make_freelancer(skills=["Python"])
        text = generate_project_recommendation_explanation(bare, P_FLASK)
        for word in ("year", "$", "budget", "category", "similar"):
            self.assertNotIn(word, text)

    def test_wording_adapts_to_real_job_postings(self):
        proj = {**P_FLASK, "_range_top": True}
        text = generate_project_recommendation_explanation(ME, proj, noun="job posting")
        self.assertIn("job posting's hourly range (up to $30/h)", text)

    def test_skills_found_in_own_bio_are_labelled(self):
        person = make_freelancer(skills=[], bio="I write Python and Flask APIs.")
        text = generate_project_recommendation_explanation(person, P_FLASK)
        self.assertIn("mentioned in your profile text rather than listed as skills", text)


# =============================================================================
# Real Upwork postings (pure scoring on sample documents)
# =============================================================================
def sample_job(job_id="j1", title="Flask API developer", **fields):
    api = {"_id": job_id, "title": title, "description": "Need a Python and Flask developer for a REST API.Hourly Range: $20.00-$40.00Posted On: February 17, 2024 09:09 UTCCategory: Web DevelopmentSkills:Python, Flask, REST APICountry: Indiaclick to apply",
           "location": "India", "is_hourly": True, "hourly_low": 20.0, "hourly_high": 40.0, "budget": None,
           "published_date": "2024-02-17 09:09:54+00:00"}
    processed = {"cleaned_description": "need a python and flask developer for a rest api.",
                 "listed_skills": ["Python", "Flask", "REST API"], "category": "Web Development"}
    api.update(fields.pop("api", {}))
    processed.update(fields.pop("processed", {}))
    return {"api": api, "processed": processed}


class TestRealJobScoring(unittest.TestCase):
    def test_job_is_described_like_a_project(self):
        hourly = fs.job_as_project(**{"api_job": sample_job()["api"], "processed": sample_job()["processed"]})
        self.assertEqual((hourly["budget_type"], hourly["budget"]), ("HOURLY", 40.0))       # top of the posted range
        self.assertEqual(hourly["required_skills"], ["Python", "Flask", "REST API"])
        self.assertIsNone(hourly["experience_level"])                                        # not in the dataset
        fixed = fs.job_as_project({"title": "x", "is_hourly": False, "budget": 500.0}, {})
        self.assertEqual((fixed["budget_type"], fixed["budget"]), ("FIXED", 500.0))
        unknown = fs.job_as_project({"title": "x", "is_hourly": None, "budget": float("nan")}, {})
        self.assertIsNone(unknown["budget_type"])
        self.assertIsNone(unknown["budget"])

    def test_budget_labels_use_only_the_postings_own_numbers(self):
        self.assertEqual(fs.format_job_budget("HOURLY", 10.0, 50.0, None), "$10–$50/h")
        self.assertEqual(fs.format_job_budget("HOURLY", None, 30.0, None), "$30/h")
        self.assertEqual(fs.format_job_budget("FIXED", None, None, 500.0), "$500 fixed")
        self.assertIsNone(fs.format_job_budget("FIXED", None, None, None))
        self.assertIsNone(fs.format_job_budget(None, None, None, 99.0))

    def test_jobs_are_ranked_with_the_same_formula(self):
        good = sample_job("good")
        weak = sample_job("weak", "Django app", processed={"listed_skills": ["Python", "Django", "Celery"]})
        logo = sample_job("logo", "Logo", processed={"listed_skills": ["Logo Design"], "category": "Graphic Design",
                                                   "cleaned_description": "need a logo."})
        ranked = fs.rank_jobs(ME, [weak, logo, good], {"good": 0.45, "weak": 0.2, "logo": 0.0})
        self.assertEqual([r["job_id"] for r in ranked], ["good", "weak"])                    # logo is not relevant
        top = ranked[0]
        self.assertEqual((top["country"], top["job_type"], top["budget_label"]), ("India", "HOURLY", "$20–$40/h"))
        self.assertEqual(top["published_date"], "2024-02-17")
        self.assertNotIn("experience", top["components_used"])                               # dataset has no experience level
        self.assertEqual(top["matching_skills"], ["Python", "Flask", "REST API"])
        self.assertIn("job posting", top["explanation"])
        self.assertTrue(0.0 <= top["match_score"] <= 1.0)

    def test_jobs_without_a_budget_or_country_stay_honest(self):
        entry = sample_job("nb", api={"location": None, "is_hourly": None, "hourly_low": None, "hourly_high": None})
        ranked = fs.rank_jobs(ME, [entry], {"nb": 0.4})
        self.assertEqual(len(ranked), 1)
        self.assertIsNone(ranked[0]["country"])
        self.assertIsNone(ranked[0]["budget_label"])
        self.assertNotIn("budget", ranked[0]["components_used"])

    def test_empty_profile_gets_no_jobs(self):
        self.assertEqual(fs.rank_jobs(make_freelancer(), [sample_job()], {"j1": 0.9}), [])


# =============================================================================
# 15. Existing Phase 1-9 functionality remains intact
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

    def test_phase7_tests_still_pass(self):
        self._assert_ok(self._run("test_phase7", ["TestCleaning", "TestTokenizer", "TestDescriptionParsing",
                                                  "TestSkillExtraction", "TestPreprocessJob"]))

    def test_phase8_tests_still_pass(self):
        self._assert_ok(self._run("ml.test_similarity", ["TestTfidfFitting", "TestCosineSimilarity", "TestModelStorage",
                                                         "TestRebuildLogic", "TestProfileText"]))

    def test_phase9_scoring_tests_still_pass_after_the_shared_helper_refactor(self):
        self._assert_ok(self._run("test_phase9", ["TestSkillMatching", "TestExperienceAndBudget", "TestTextSimilarity",
                                                  "TestCombinedScore", "TestRanking", "TestExplanation", "TestModelLoading"]))

    def test_flask_app_auth_and_new_route(self):
        import app as app_module
        flask_app = app_module.app
        self.assertTrue({"auth", "client", "freelancer", "admin", "projects", "freelancers", "jobs"} <= set(flask_app.blueprints))
        self.assertIn("freelancer.recommended_projects", flask_app.view_functions)
        self.assertIn("client.project_recommendations", flask_app.view_functions)             # Phase 9 route still there
        client = flask_app.test_client()
        for path in ("/", "/login", "/register"):
            self.assertEqual(client.get(path).status_code, 200, path)
        for path in ("/freelancer/dashboard", "/freelancer/recommendations", "/freelancer/recommendations?source=jobs",
                     "/client/projects", "/admin/dashboard"):
            response = client.get(path)
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"], path)


# =============================================================================
# 13-14. Authorization + MongoDB storage (needs MongoDB; uses a TEST database)
# =============================================================================
class TestRoutesAndStorage(unittest.TestCase):
    TEST_DB = "freelance_match_test_phase10"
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

        cls.client_a = user("Secret Client A", "client.a@example.com", "CLIENT")
        cls.client_b = user("Secret Client B", "client.b@example.com", "CLIENT")
        cls.f1 = user("Fiona Python", "fiona@example.com", "FREELANCER")
        update_freelancer_profile(cls.f1, {"professional_title": "Python Backend Developer", "bio": "I build REST APIs with Flask and MongoDB.",
                                           "skills": "Python, Flask, MongoDB, REST API", "experience_years": "2", "hourly_rate": "25",
                                           "category": "Web Development", "location": "India"})
        cls.f2 = user("Dana Designer", "dana@example.com", "FREELANCER")
        update_freelancer_profile(cls.f2, {"professional_title": "Logo Designer", "bio": "Branding and logo design.",
                                           "skills": "Logo Design, Illustrator", "category": "Graphic Design"})
        cls.f3 = user("Eli Empty", "eli@example.com", "FREELANCER")                           # profile never filled in
        cls.db.users.insert_one({"name": "Root Admin", "email": "admin@example.com", "password_hash": hash_password(cls.PASSWORD),
                                 "role": "ADMIN", "created_at": datetime.now(timezone.utc), "updated_at": datetime.now(timezone.utc)})

        skills = ["Python", "Flask", "MongoDB", "REST API"]
        base = {"description": "Build backend services.", "budget": "30", "budget_type": "HOURLY",
                "experience_level": "INTERMEDIATE", "category": "Web Development"}
        cls.python_projects = []
        for i in range(12):                                   # 12 relevant OPEN projects -> 2 pages
            cls.python_projects.append(create_project(cls.client_a, {**base, "title": f"Backend project {i:02d}",
                                                                      "required_skills": ", ".join(skills[: (i % 4) + 1])}))
        cls.design_project = create_project(cls.client_b, {"title": "Bakery logo", "description": "Logo and branding for a bakery.",
                                                           "required_skills": "Logo Design, Illustrator", "category": "Graphic Design"})
        cls.closed_project = create_project(cls.client_a, {**base, "title": "Closed flask project", "required_skills": "Python, Flask"})
        cls.db.projects.update_one({"_id": ObjectId(cls.closed_project)}, {"$set": {"status": "CLOSED"}})
        cls.applied_project = create_project(cls.client_a, {**base, "title": "Already applied project", "required_skills": "Python, Flask, MongoDB, REST API"})
        # an application document (fixture): the workflow itself arrives in a later phase
        cls.db.applications.insert_one({"project_id": ObjectId(cls.applied_project), "freelancer_id": ObjectId(cls.f1),
                                        "status": "PENDING", "applied_at": datetime.now(timezone.utc)})

        # real-format job postings -> the REAL Phase 7 function produces their processed records
        raw = [
            ("Flask API developer needed", "Need a Python and Flask developer to build a REST API.", "Hourly Range: $20.00-$40.00", True, 20.0, 40.0, None, "India", "Web Development", "Python, Flask, REST API"),
            ("Logo for coffee brand", "I need a logo and branding for my coffee brand.", "Budget: $200", False, None, None, 200.0, "Canada", "Graphic Design", "Logo Design, Illustrator"),
            ("MongoDB and Python scripts", "Write Python scripts that load data into MongoDB.", "Budget: $500", False, None, None, 500.0, "Germany", "Web Development", "Python, MongoDB"),
        ]
        cls.job_titles = {}
        fixtures = []
        for title, body, marker, hourly, low, high, budget, country, category, skill_list in raw:
            description = (f"{body}{marker}Posted On: February 17, 2024 09:09 UTCCategory: {category}Skills:{skill_list}"
                           f"Skills:{skill_list}Country: {country}click to apply")
            api = {"_id": ObjectId(), "external_id": f"https://example.com/{title}", "source_url": f"https://example.com/{title}",
                   "title": title, "description": description, "location": country, "is_hourly": hourly, "hourly_low": low,
                   "hourly_high": high, "budget": budget, "published_date": "2024-02-17 09:09:54+00:00"}
            fixtures.append(api)
            cls.job_titles[title] = api["_id"]
        cls.db.api_jobs.insert_many(fixtures)
        records = [preprocess_job(a).record for a in fixtures]
        cls.db.ml_processed_jobs.insert_many([dict(r) for r in records])

        # ONE Phase 8-style model for the whole class: the sample corpus + the fixture jobs
        vectorizer, matrix = fit_tfidf(CORPUS + [r["processed_text"] for r in records], _CONFIG)
        cls.model = TfidfModel(vectorizer=vectorizer, matrix=matrix,
                               job_ids=[f"j{i}" for i in range(len(CORPUS))] + [str(a["_id"]) for a in fixtures],
                               metadata={"created_at": "2026-01-01T00:00:00+00:00"})
        cls.job_fixture_ids = {a["_id"] for a in fixtures}

    def setUp(self):
        self.db.recommendations.delete_many({})              # test database only; every test starts clean

    def _login(self, email):
        client = self.app.test_client()
        self.assertEqual(client.post("/login", data={"email": email, "password": self.PASSWORD}).status_code, 302)
        return client

    def _page(self, email="fiona@example.com", query=""):
        return self._login(email).get(f"/freelancer/recommendations{query}")

    def _stored(self, freelancer_id=None, rec_type="freelancer_to_project"):
        from bson import ObjectId
        query = {"recommendation_type": rec_type}
        if freelancer_id:
            query["freelancer_id"] = ObjectId(freelancer_id)
        return list(self.db.recommendations.find(query))

    # ---- authorization (requirement 13) ------------------------------------------
    def test_freelancer_sees_recommended_projects(self):
        response = self._page()
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Recommended for You", html)
        self.assertIn("Backend project", html)
        self.assertIn("Why this match", html)
        self.assertIn("View Project", html)
        self.assertNotIn("Bakery logo", html)                  # unrelated project
        self.assertNotIn("Closed flask project", html)         # closed projects are excluded
        self.assertNotIn("Already applied project", html)      # applied-to projects are excluded
        self.assertNotIn(">Apply<", html)                      # application workflow does not exist yet
        self.assertNotIn("Save Project", html)                 # saving projects does not exist yet

    def test_no_private_client_information_is_shown(self):
        html = self._page().get_data(as_text=True)
        for secret in ("Secret Client", "client.a@example.com", "client_id", "password", "pbkdf2", "scrypt"):
            self.assertNotIn(secret, html)

    def test_only_freelancers_can_open_the_page(self):
        self.assertEqual(self._login("client.a@example.com").get("/freelancer/recommendations").status_code, 403)
        self.assertEqual(self._login("admin@example.com").get("/freelancer/recommendations").status_code, 403)
        anonymous = self.app.test_client().get("/freelancer/recommendations")
        self.assertEqual(anonymous.status_code, 302)
        self.assertIn("/login", anonymous.headers["Location"])

    def test_a_freelancer_can_only_ever_see_their_own_recommendations(self):
        """There is no freelancer id in the URL; ids in the query string are ignored."""
        import re
        titles = lambda html: sorted(re.findall(r"<h5 class=\"mb-1\">([^<]+)</h5>", html))
        client = self._login("fiona@example.com")
        own = titles(client.get("/freelancer/recommendations").get_data(as_text=True))
        for tamper in (f"?freelancer_id={self.f2}", f"?user_id={self.f2}", f"?id={self.f2}"):
            self.assertEqual(titles(client.get("/freelancer/recommendations" + tamper).get_data(as_text=True)), own, tamper)
        designer = titles(self._page("dana@example.com").get_data(as_text=True))
        self.assertEqual(designer, ["Bakery logo"])             # a different freelancer gets different results
        self.assertNotIn("Bakery logo", own)

    def test_incomplete_profile_is_asked_to_complete_it(self):
        response = self._page("eli@example.com")
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Complete your profile", html)
        self.assertNotIn("Why this match", html)
        self.assertEqual(self._stored(self.f3), [])

    def test_invalid_and_unknown_freelancer_ids_are_handled_safely(self):
        from bson import ObjectId
        self.assertEqual(fs.recommend_projects_for_freelancer("not-an-id"), [])
        self.assertEqual(fs.recommend_projects_for_freelancer(None), [])
        self.assertEqual(fs.recommend_projects_for_freelancer(str(ObjectId())), [])
        self.assertEqual(fs.recommend_projects_for_freelancer(ObjectId(self.f3)), [])        # incomplete profile
        self.assertEqual(len(fs.recommend_projects_for_freelancer(self.f1, top_n=5, store=False)), 5)
        self.assertEqual(len(fs.recommend_projects_for_freelancer(self.f1, top_n=10, store=False)), 10)

    # ---- storage (requirement 14) -------------------------------------------------
    def test_recommendations_are_stored_correctly(self):
        from bson import ObjectId
        self._page()
        stored = self._stored(self.f1)
        self.assertEqual(len(stored), 12)                                      # the 12 relevant open projects
        self.assertEqual(len({d["project_id"] for d in stored}), 12)
        known = {ObjectId(p) for p in self.python_projects}
        for doc in stored:
            self.assertEqual(doc["recommendation_type"], "freelancer_to_project")
            self.assertIn(doc["project_id"], known)
            self.assertEqual(doc["freelancer_id"], ObjectId(self.f1))
            self.assertTrue(0.0 <= doc["match_score"] <= 1.0)
            for field in ("matching_skills", "missing_skills", "explanation", "created_at", "generated_at", "algorithm_version",
                          "weights", "text_similarity", "category_score", "components_used", "model_info"):
                self.assertIn(field, doc)
            self.assertTrue(doc["explanation"])
        self.assertEqual(stored[0]["model_info"]["tfidf_documents"], self.model.n_documents)
        self.assertNotIn(ObjectId(self.closed_project), {d["project_id"] for d in stored})
        self.assertNotIn(ObjectId(self.applied_project), {d["project_id"] for d in stored})

    def test_viewing_again_updates_instead_of_duplicating(self):
        client = self._login("fiona@example.com")
        client.get("/freelancer/recommendations")
        first = {d["project_id"]: d for d in self._stored(self.f1)}
        client.get("/freelancer/recommendations")
        client.get("/freelancer/recommendations?page=2")
        second = {d["project_id"]: d for d in self._stored(self.f1)}
        self.assertEqual(set(first), set(second))
        for pid in first:
            self.assertEqual(first[pid]["created_at"], second[pid]["created_at"])
            self.assertEqual(first[pid]["match_score"], second[pid]["match_score"])
            self.assertGreaterEqual(second[pid]["generated_at"], first[pid]["generated_at"])

    def test_closed_or_applied_projects_disappear_from_stored_results(self):
        from datetime import datetime, timezone
        from bson import ObjectId
        client = self._login("fiona@example.com")
        client.get("/freelancer/recommendations")
        victim, applied = ObjectId(self.python_projects[0]), ObjectId(self.python_projects[1])
        self.assertIn(victim, {d["project_id"] for d in self._stored(self.f1)})
        try:
            self.db.projects.update_one({"_id": victim}, {"$set": {"status": "CLOSED"}})
            self.db.applications.insert_one({"project_id": applied, "freelancer_id": ObjectId(self.f1), "status": "PENDING",
                                             "applied_at": datetime.now(timezone.utc)})
            html = client.get("/freelancer/recommendations").get_data(as_text=True)
            ids = {d["project_id"] for d in self._stored(self.f1)}
            self.assertNotIn(victim, ids)
            self.assertNotIn(applied, ids)
            self.assertEqual(len(ids), 10)
            self.assertNotIn("Backend project 00", html)
            self.assertNotIn("Backend project 01", html)
        finally:
            self.db.projects.update_one({"_id": victim}, {"$set": {"status": "OPEN"}})
            self.db.applications.delete_many({"project_id": applied})

    def test_pagination(self):
        client = self._login("fiona@example.com")
        page1 = client.get("/freelancer/recommendations").get_data(as_text=True)
        page2 = client.get("/freelancer/recommendations?page=2").get_data(as_text=True)
        self.assertEqual(page1.count('class="fm-rec-card"'), 10)
        self.assertEqual(page2.count('class="fm-rec-card"'), 2)
        self.assertEqual(client.get("/freelancer/recommendations?page=999").get_data(as_text=True).count('class="fm-rec-card"'), 2)
        self.assertEqual(client.get("/freelancer/recommendations?page=abc").status_code, 200)

    def test_page_still_works_when_the_text_model_is_missing(self):
        warning = "Text similarity is switched off because the TF-IDF model has not been trained yet"
        with mock.patch.object(rs, "_get_text_model", return_value=(None, warning)):
            response = self._page()
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("switched off", html)
        self.assertIn("Backend project", html)

    # ---- Phase 9 and Phase 10 share the collection safely ----------------------------
    def test_phase9_recommendations_are_never_overwritten_or_deleted(self):
        from bson import ObjectId
        project_id = self.python_projects[3]                      # needs all 4 of Fiona's skills
        owner = self._login("client.a@example.com")
        self.assertEqual(owner.get(f"/client/projects/{project_id}/recommendations").status_code, 200)      # Phase 9
        phase9_before = {d["freelancer_id"]: d for d in self._stored(rec_type="client_to_freelancer")
                         if d["project_id"] == ObjectId(project_id)}
        self.assertIn(ObjectId(self.f1), phase9_before)

        self._page()                                                                                         # Phase 10
        same_pair = list(self.db.recommendations.find({"project_id": ObjectId(project_id), "freelancer_id": ObjectId(self.f1)}))
        self.assertEqual(sorted(d["recommendation_type"] for d in same_pair), ["client_to_freelancer", "freelancer_to_project"])

        phase9_after = {d["freelancer_id"]: d for d in self._stored(rec_type="client_to_freelancer")
                        if d["project_id"] == ObjectId(project_id)}
        self.assertEqual(set(phase9_before), set(phase9_after))
        for fid, doc in phase9_before.items():                    # Phase 9 documents are byte-for-byte untouched
            self.assertEqual(doc, phase9_after[fid])

        count10 = len(self._stored(self.f1))
        owner.get(f"/client/projects/{project_id}/recommendations")                                          # Phase 9 again
        self.assertEqual(len(self._stored(self.f1)), count10)    # ...does not remove Phase 10 documents
        self._page()
        self.assertEqual(len([d for d in self._stored(rec_type="client_to_freelancer") if d["project_id"] == ObjectId(project_id)]),
                         len(phase9_before))                      # ...and Phase 10 does not remove Phase 9 documents

    def test_phase9_documents_created_before_phase10_are_migrated(self):
        from datetime import datetime, timezone
        from bson import ObjectId
        self.db.recommendations.drop()
        self.db.recommendations.create_index([("project_id", 1), ("freelancer_id", 1)], unique=True)    # Phase 9's old index
        legacy = {"project_id": ObjectId(self.python_projects[0]), "freelancer_id": ObjectId(self.f1),
                  "match_score": 0.5, "created_at": datetime.now(timezone.utc)}                         # no recommendation_type
        self.db.recommendations.insert_one(dict(legacy))
        rs.ensure_recommendation_indexes(self.db)
        migrated = self.db.recommendations.find_one({"project_id": legacy["project_id"]})
        self.assertEqual(migrated["recommendation_type"], "client_to_freelancer")
        self.assertEqual(migrated["match_score"], 0.5)
        self.assertNotIn("project_id_1_freelancer_id_1", self.db.recommendations.index_information())
        self.db.recommendations.insert_one({"recommendation_type": "freelancer_to_project",           # same pair, other direction
                                            "project_id": legacy["project_id"], "freelancer_id": legacy["freelancer_id"]})
        from pymongo.errors import DuplicateKeyError
        with self.assertRaises(DuplicateKeyError):                                                      # same type + pair still unique
            self.db.recommendations.insert_one({"recommendation_type": "freelancer_to_project",
                                                "project_id": legacy["project_id"], "freelancer_id": legacy["freelancer_id"]})
        rs.ensure_recommendation_indexes(self.db)                                                      # idempotent
        self.assertEqual(self.db.recommendations.count_documents({}), 2)

    # ---- real Upwork postings ------------------------------------------------------------
    def test_real_job_tab(self):
        before = {d["_id"]: d for d in self.db.api_jobs.find({"_id": {"$in": list(self.job_fixture_ids)}})}
        response = self._page(query="?source=jobs")
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Flask API developer needed", html)
        self.assertIn("India", html)
        self.assertIn("$20–$40/h", html)
        self.assertIn("View Job", html)
        self.assertIn("/jobs/" + str(self.job_titles["Flask API developer needed"]), html)
        self.assertNotIn("Logo for coffee brand", html)              # unrelated posting
        self.assertNotIn("click to apply", html)                     # scraped trailer is not shown
        self.assertEqual(self.db.recommendations.count_documents({}), 0)                 # real jobs are not stored
        after = {d["_id"]: d for d in self.db.api_jobs.find({"_id": {"$in": list(self.job_fixture_ids)}})}
        self.assertEqual(before, after)                              # read-only

    def test_real_job_tab_without_a_model_explains_what_to_do(self):
        warning = "Text similarity is switched off because the TF-IDF model has not been trained yet"
        with mock.patch.object(rs, "_get_text_model", return_value=(None, warning)):
            html = self._page(query="?source=jobs").get_data(as_text=True)
        self.assertIn("python ml/train_model.py", html)
        self.assertNotIn("Why this match", html)

    def test_other_collections_are_untouched_by_viewing(self):
        names = ("users", "freelancers", "clients", "projects", "applications", "api_jobs", "ml_processed_jobs")
        counts = {c: self.db[c].count_documents({}) for c in names}
        client = self._login("fiona@example.com")
        client.get("/freelancer/recommendations")
        client.get("/freelancer/recommendations?source=jobs")
        client.get("/freelancer/recommendations?page=2")
        self.assertEqual(counts, {c: self.db[c].count_documents({}) for c in names})

    def test_zz_real_api_jobs_unchanged(self):
        after = self.fingerprint_collection(self.client_db[self.real_db_name]["api_jobs"])
        self.assertEqual(self.api_before, after)                      # every field of every document identical
        self.assertEqual(after[0], EXPECTED_API_JOBS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
