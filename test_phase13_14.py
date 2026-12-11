"""
Phase 13 & 14 tests - analytics, model-evaluation metrics, security, deployment configuration.

Run from the project root:

    python -m unittest test_phase13_14 -v          (or:  python run_tests.py   for ALL suites + a report)

WHAT RUNS WHERE
---------------
* Classes up to and including TestDeploymentConfig need NO MongoDB. They check the metric maths against
  hand-calculated values, config validation, CSRF, login throttling, security headers, access control,
  the admin pages (rendered with stubbed data) and the deployment files.
* TestAnalyticsAndEvaluationWithDatabase needs MongoDB (skipped automatically when it is not running).
  It seeds a THROW-AWAY database `freelance_match_test_phase13` with known data, checks every analytics
  number against it, runs the evaluation on it, and confirms the workflow wrote nothing it should not.
* TestRealDataSafety only READS your real database (skipped if MongoDB is not running).

SAFETY FOR YOUR REAL DATA
-------------------------
Nothing here writes to, drops or clears your real `freelance_match` database. The throw-away database is
created and dropped by the test; the real `api_jobs`, users, freelancers, clients, projects and
applications are only read.
"""

import hashlib
import importlib.util
import os
import re
import unittest
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path
from unittest import mock

# The pages of earlier phases post forms without a CSRF token, so the DB workflow tests below run with the
# check off. The CSRF tests turn it ON explicitly through app.config, whatever this default is.
os.environ.setdefault("CSRF_ENABLED", "false")

import services.analytics_service as an
import services.evaluation_service as ev

ROOT = Path(__file__).resolve().parent
PASSWORD = "Passw0rd1"
# SHA-256 of dataset/upwork-jobs.csv in the project as originally supplied (Phase 11 archive).
ORIGINAL_CSV_SHA256 = "e8b3a7cb1c763d7b20451d8008799b2064c0787e2bd183a52896c98a7933410a"
EXPECTED_API_JOBS = 53058


def get_app():
    import app as app_module
    return app_module.app


# =============================================================================
# 1. Metric maths - hand-calculated expectations (no database)
# =============================================================================
class TestMetrics(unittest.TestCase):
    RANKED = ["a", "b", "c", "d", "e"]
    RELEVANT = {"b", "d"}

    def test_precision_recall_f1_by_hand(self):
        self.assertEqual(ev.precision_at_k(self.RANKED, self.RELEVANT, 1), 0.0)
        self.assertEqual(ev.precision_at_k(self.RANKED, self.RELEVANT, 2), 0.5)
        self.assertAlmostEqual(ev.precision_at_k(self.RANKED, self.RELEVANT, 3), 1 / 3)
        self.assertAlmostEqual(ev.precision_at_k(self.RANKED, self.RELEVANT, 5), 0.4)
        self.assertEqual(ev.recall_at_k(self.RANKED, self.RELEVANT, 2), 0.5)
        self.assertEqual(ev.recall_at_k(self.RANKED, self.RELEVANT, 5), 1.0)
        # F1 at K=5: P=0.4, R=1.0 -> 2*0.4*1/(1.4)
        self.assertAlmostEqual(ev.f1_score(0.4, 1.0), 0.8 / 1.4)
        self.assertEqual(ev.f1_score(0.0, 0.0), 0.0)
        self.assertIsNone(ev.f1_score(None, 0.5))

    def test_short_rankings_and_empty_labels(self):
        self.assertEqual(ev.precision_at_k(["a"], {"a"}, 5), 0.2)       # fewer than K results are penalised
        self.assertIsNone(ev.recall_at_k(self.RANKED, set(), 3))        # undefined, not 0
        self.assertIsNone(ev.precision_at_k(self.RANKED, self.RELEVANT, 0))
        self.assertEqual(ev.precision_at_k([], self.RELEVANT, 3), 0.0)

    def test_reciprocal_rank(self):
        self.assertEqual(ev.reciprocal_rank(self.RANKED, self.RELEVANT), 0.5)
        self.assertEqual(ev.reciprocal_rank(["x", "y", "z"], {"z"}), 1 / 3)
        self.assertEqual(ev.reciprocal_rank(["x"], {"nothing"}), 0.0)
        self.assertEqual(ev.reciprocal_rank([], {"a"}), 0.0)

    def test_random_baseline_matches_brute_force(self):
        """The analytic expectation of a random ranking equals the average over EVERY permutation."""
        for n, r in ((4, 1), (5, 2), (5, 5), (6, 3)):
            items = list(range(n))
            relevant = set(range(r))
            perms = list(permutations(items))
            brute_mrr = sum(ev.reciprocal_rank(list(p), relevant) for p in perms) / len(perms)
            self.assertAlmostEqual(ev.expected_random_mrr(n, r), brute_mrr, msg=(n, r))
            for k in (1, 2, 3, n):
                brute_p = sum(ev.precision_at_k(list(p), relevant, k) for p in perms) / len(perms)
                brute_r = sum(ev.recall_at_k(list(p), relevant, k) for p in perms) / len(perms)
                self.assertAlmostEqual(ev.expected_random_precision(n, r, k), brute_p, msg=(n, r, k))
                self.assertAlmostEqual(ev.expected_random_recall(n, r, k), brute_r, msg=(n, r, k))
        self.assertAlmostEqual(ev.expected_random_mrr(4, 1), (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
        self.assertIsNone(ev.expected_random_mrr(0, 1))
        self.assertIsNone(ev.expected_random_mrr(3, 5))

    def test_histogram(self):
        counts = ev.histogram([0, 0.05, 0.1, 0.99, 1.0, None, -0.1, 1.5])
        self.assertEqual(sum(counts), 5)
        self.assertEqual((counts[0], counts[1], counts[9]), (2, 1, 2))
        self.assertEqual(ev.histogram([]), [0] * 10)

    def test_split_is_deterministic_and_roughly_proportional(self):
        ids = [f"user-{i}" for i in range(2000)]
        first = [ev.assign_split(i) for i in ids]
        self.assertEqual(first, [ev.assign_split(i) for i in ids])
        share = first.count("validation") / len(ids)
        self.assertTrue(0.25 < share < 0.35, share)
        self.assertNotEqual(first, [ev.assign_split(i, seed=999) for i in ids])
        self.assertEqual(set(first), {"validation", "evaluation"})
        self.assertEqual({ev.assign_split(i, 0.0) for i in ids}, {"evaluation"})

    def test_coverage(self):
        queries = [{"ranked": ["a", "b", "c"], "catalog_size": 10}, {"ranked": ["b", "x", "y"], "catalog_size": 10}]
        self.assertEqual(ev.catalog_coverage(queries, 2), 3 / 10)        # a, b, x
        self.assertEqual(ev.catalog_coverage(queries, 3), 5 / 10)        # a, b, c, x, y
        self.assertIsNone(ev.catalog_coverage([], 3))

    def _queries(self):
        return [
            {"id": "q1", "ranked": ["a", "b", "c"], "relevant": {"applied": {"b"}}, "catalog_size": 10},
            {"id": "q2", "ranked": ["x", "y", "z"], "relevant": {"applied": {"z", "w"}}, "catalog_size": 10},
            {"id": "q3", "ranked": ["a"], "relevant": {"applied": set()}, "catalog_size": 10},      # no label -> skipped
        ]

    def test_aggregation_by_hand(self):
        result = ev.evaluate_queries(self._queries(), "applied", ks=(1, 3), min_queries=2)
        self.assertEqual(result["n_queries"], 2)                          # q3 has no relevant item
        self.assertTrue(result["reliable"])
        k1, k3 = result["at_k"]["1"], result["at_k"]["3"]
        self.assertEqual((k1["precision"], k1["recall"], k1["hit_rate"]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(k3["precision"], (1 / 3 + 1 / 3) / 2)
        self.assertAlmostEqual(k3["recall"], (1.0 + 0.5) / 2)
        self.assertEqual(k3["hit_rate"], 1.0)
        # q1: first hit at rank 2, q2: first hit at rank 3
        self.assertAlmostEqual(result["mrr"], (1 / 2 + 1 / 3) / 2)
        self.assertAlmostEqual(result["random_mrr"], (ev.expected_random_mrr(10, 1) + ev.expected_random_mrr(10, 2)) / 2)
        self.assertAlmostEqual(k3["random_precision"], (ev.expected_random_precision(10, 1, 3) + ev.expected_random_precision(10, 2, 3)) / 2)

    def test_few_queries_are_flagged_not_reliable(self):
        result = ev.evaluate_queries(self._queries(), "applied", ks=(3,))
        self.assertEqual(result["n_queries"], 2)
        self.assertFalse(result["reliable"])                              # default needs 5

    def test_no_labels_means_no_numbers(self):
        """No data -> no metrics at all. Nothing is filled in."""
        for queries in ([], [{"id": "q", "ranked": ["a"], "relevant": {"applied": set()}, "catalog_size": 3}]):
            result = ev.evaluate_queries(queries, "applied", ks=(1, 3))
            self.assertEqual(result["n_queries"], 0)
            self.assertEqual(result["at_k"], {})
            self.assertIsNone(result["mrr"])
            self.assertFalse(result["reliable"])

    def test_perfect_and_worst_rankings(self):
        perfect = [{"id": i, "ranked": ["hit", "a", "b"], "relevant": {"applied": {"hit"}}, "catalog_size": 3} for i in range(6)]
        worst = [{"id": i, "ranked": ["a", "b", "c"], "relevant": {"applied": {"hit"}}, "catalog_size": 4} for i in range(6)]
        self.assertEqual(ev.evaluate_queries(perfect, "applied", (1,))["mrr"], 1.0)
        self.assertEqual(ev.evaluate_queries(perfect, "applied", (1,))["at_k"]["1"]["precision"], 1.0)
        self.assertEqual(ev.evaluate_queries(worst, "applied", (3,))["mrr"], 0.0)
        self.assertEqual(ev.evaluate_queries(worst, "applied", (3,))["at_k"]["3"]["recall"], 0.0)

    def test_split_results_keep_the_parts_separate(self):
        queries = [{"id": f"q{i}", "ranked": ["hit"], "relevant": {"applied": {"hit"}}, "catalog_size": 3,
                    "split": "validation" if i < 2 else "evaluation"} for i in range(5)]
        parts = ev.split_results(queries, "applied", (1,))
        self.assertEqual((parts["validation"]["n_queries"], parts["evaluation"]["n_queries"], parts["pooled"]["n_queries"]), (2, 3, 5))

    def test_score_summary_describes_but_does_not_score_accuracy(self):
        queries = [{"ranked": ["a", "b"], "scores": [0.9, 0.3], "text_scores": [0.5, None], "relevant": {"applied": {"a"}}},
                   {"ranked": [], "scores": [], "text_scores": [], "relevant": {"applied": set()}}]
        summary = ev.score_summary(queries)
        self.assertEqual(summary["scores_counted"], 2)
        self.assertAlmostEqual(summary["match_score_mean"], 0.6)
        self.assertEqual(summary["mean_score_of_applied_items"], 0.9)
        self.assertEqual(summary["mean_score_of_other_items"], 0.3)
        self.assertEqual(summary["queries_with_no_recommendations"], 1)
        self.assertNotIn("accuracy", summary)


def sample_report(n_queries=6):
    queries = [{"id": f"q{i}", "ranked": ["hit", "b", "c"], "scores": [0.8, 0.5, 0.2], "text_scores": [0.4, None, 0.1],
                "relevant": {"applied": {"hit"}, "positive": set()}, "catalog_size": 5,
                "split": "evaluation"} for i in range(n_queries)]
    direction = ev._direction_report("Sample direction", queries, 5, 0, (1, 3))
    return {"generated_at": datetime(2026, 1, 1, 12, 0), "ks": ["1", "3"], "settings": {}, "text_model": {"used": False, "note": "n/a"},
            "data": {"applications_total": 6, "applications_by_status": {"PENDING": 6}, "freelancers": 3, "projects": 5, "open_projects": 5},
            "preparation": ["step one"], "definitions": {"mrr": "x"}, "limitations": ev.LIMITATIONS,
            "freelancer_to_project": direction, "client_to_freelancer": direction}


class TestReportFormatting(unittest.TestCase):
    def test_markdown_contains_the_computed_numbers_and_the_limitations(self):
        text = ev.render_markdown(sample_report())
        self.assertIn("Precision@K", text)
        self.assertIn("1.000", text)                         # perfect ranking in the sample
        self.assertIn("Limitations", text)
        self.assertIn("proxy", text.lower())
        self.assertNotIn("not reliable", text.split("Evaluation split")[1].split("Validation")[0])    # 6 queries >= 5

    def test_markdown_flags_a_tiny_sample(self):
        self.assertIn("not reliable", ev.render_markdown(sample_report(n_queries=2)))

    def test_markdown_for_a_report_with_no_labels_has_no_numbers(self):
        text = ev.render_markdown(sample_report(n_queries=0))
        self.assertIn("No queries with relevant items", text)

    def test_chart_payload(self):
        self.assertEqual(ev.build_chart_payload(None), {})
        charts = ev.build_chart_payload(sample_report())
        self.assertEqual(charts["f2pMetrics"]["labels"], ["K=1", "K=3"])
        self.assertEqual(charts["f2pMetrics"]["datasets"][0]["data"], [1.0, 0.3333])
        empty = ev.build_chart_payload(sample_report(n_queries=0))
        self.assertEqual(empty["f2pMetrics"]["datasets"], [])            # drawn as an empty state, never as made-up bars

    def test_the_evaluation_code_only_writes_one_report_row(self):
        source = (ROOT / "services" / "evaluation_service.py").read_text(encoding="utf-8")
        for forbidden in ("delete_one", "delete_many", "update_one", "update_many", "replace_one", "bulk_write",
                          "drop(", "drop_collection", "store_recommendations", "store_project_recommendations"):
            self.assertNotIn(forbidden, source, forbidden)
        self.assertEqual(source.count("insert_one"), 1)
        self.assertNotIn("api_jobs", source.replace("never touches `api_jobs`", ""))


# =============================================================================
# 2. Analytics helpers + chart payload (no database)
# =============================================================================
def sample_analytics(populated=False):
    n = 5 if populated else 0
    recs = {kind: {"label": an.TYPE_LABELS[kind], "total": n, "scored": n, "average": 0.5 if populated else None,
                   "highest": 0.9 if populated else None, "lowest": 0.1 if populated else None,
                   "distribution": [0, 1, 0, 0, 0, 1, 0, 0, 0, 1] if populated else [0] * 10,
                   "distribution_labels": an.SCORE_LABELS, "distinct_projects": 2 if populated else 0,
                   "distinct_freelancers": 3 if populated else 0} for kind in an.RECOMMENDATION_TYPES}
    status = {s: (1 if populated else 0) for s in an.APPLICATION_STATUSES}
    months = an._month_labels(12, datetime(2026, 11, 27, tzinfo=timezone.utc))
    return {
        "stats": {"users_total": 4 * n, "freelancers": 2 * n, "clients": n, "admins": 1 if populated else 0,
                  "projects_total": 3 * n, "projects_by_status": {"OPEN": 2 * n, "IN_PROGRESS": n, "CLOSED": 0},
                  "projects_active": 3 * n, "projects_completed": None, "completed_supported": False,
                  "applications_total": sum(status.values()), "applications_by_status": status,
                  "recommendations_stored": {k: n for k in an.RECOMMENDATION_TYPES}},
        "projects": {"categories": [("Web Development", 3)] if populated else [], "budget_types": [], "experience_levels": []},
        "recommendations": recs,
        "skills": {"required_by_projects": [("python", 3)] if populated else [],
                   "offered_by_freelancers": [("python", 2)] if populated else [],
                   "matched_in_recommendations": {k: ([("flask", 2)] if populated else []) for k in an.RECOMMENDATION_TYPES}},
        "conversion": {"applications_total": sum(status.values()), "by_status": status, "decided": 2 if populated else 0,
                       "acceptance_rate": 0.2 if populated else None, "shortlist_or_accept_rate": 0.4 if populated else None,
                       "withdrawal_rate": 0.2 if populated else None,
                       "recommended_before_applying": ({"examined": 5, "client_to_freelancer": 3, "freelancer_to_project": 1,
                                                        "either": 3, "either_rate": 0.6} if populated else None)},
        "monthly": {"labels": months, "users": [0] * 11 + [n], "projects": [0] * 12, "applications": [0] * 12,
                    "recommendations": {k: [0] * 12 for k in an.RECOMMENDATION_TYPES}},
        "recent": ([{"when": datetime(2026, 11, 20, 10, 0), "icon": "fa-user-plus", "kind": "Sign-up",
                     "text": "Asha registered as a freelancer"}] if populated else []),
    }


class TestAnalyticsHelpers(unittest.TestCase):
    def test_month_labels_cross_the_year_boundary(self):
        labels = an._month_labels(3, datetime(2026, 2, 15, tzinfo=timezone.utc))
        self.assertEqual(labels, ["2025-12", "2026-01", "2026-02"])
        self.assertEqual(len(an._month_labels(12)), 12)
        self.assertEqual(an._month_start("2026-02"), datetime(2026, 2, 1, tzinfo=timezone.utc))

    def test_score_bins_cover_zero_to_one_hundred(self):
        self.assertEqual(len(an.SCORE_LABELS), 10)
        self.assertEqual((an.SCORE_LABELS[0], an.SCORE_LABELS[-1]), ("0–10%", "90–100%"))

    def test_chart_payload_shape_with_data(self):
        charts = an.build_chart_payload(sample_analytics(populated=True))
        for key in ("users", "projectStatus", "projectCategories", "applicationStatus", "scoreDistribution",
                    "requiredSkills", "matchedSkills", "monthlyActivity", "recommendationActivity"):
            self.assertIn(key, charts)
            self.assertEqual(len(charts[key]["labels"]) > 0, True, key)
            for dataset in charts[key]["datasets"]:
                self.assertEqual(len(dataset["data"]), len(charts[key]["labels"]), key)
        self.assertEqual(charts["users"]["datasets"][0]["data"], [10, 5, 1])
        self.assertEqual(charts["matchedSkills"]["labels"], ["flask"])
        self.assertEqual(charts["matchedSkills"]["datasets"][0]["data"], [4])      # both directions combined (2 + 2)

    def test_chart_payload_with_an_empty_database_has_only_zeros(self):
        charts = an.build_chart_payload(sample_analytics(populated=False))
        for key, cfg in charts.items():
            for dataset in cfg["datasets"]:
                self.assertEqual(sum(dataset["data"]), 0, key)

    def test_the_analytics_code_is_read_only(self):
        source = (ROOT / "services" / "analytics_service.py").read_text(encoding="utf-8")
        for forbidden in ("insert_one", "insert_many", "update_one", "update_many", "delete_one", "delete_many",
                          "replace_one", "bulk_write", "drop(", "create_index", "$out", "$merge", "api_jobs"):
            self.assertNotIn(forbidden, source.replace("never touches `api_jobs`", ""), forbidden)


# =============================================================================
# 3. Security (no database)
# =============================================================================
class TestConfigSecurity(unittest.TestCase):
    def _config(self, **values):
        base = dict(PRODUCTION=True, SECRET_KEY="x" * 40, MONGO_URI="mongodb+srv://user:pw@cluster0.example.mongodb.net/db")
        base.update(values)
        return type("C", (), base)

    def test_production_refuses_a_missing_or_placeholder_secret_key(self):
        from config import ConfigError, validate_config
        for bad in ("", "dev-secret-key-change-me", "changeme", "short", None):
            with self.assertRaises(ConfigError, msg=repr(bad)):
                validate_config(self._config(SECRET_KEY=bad))

    def test_production_refuses_a_local_database(self):
        from config import ConfigError, validate_config
        for uri in ("mongodb://localhost:27017/freelance_match", "mongodb://127.0.0.1/db"):
            with self.assertRaises(ConfigError):
                validate_config(self._config(MONGO_URI=uri))

    def test_a_good_production_config_and_any_development_config_pass(self):
        from config import validate_config
        validate_config(self._config())
        validate_config(self._config(PRODUCTION=False, SECRET_KEY="dev-secret-key-change-me", MONGO_URI="mongodb://localhost/x"))

    def test_production_is_detected_from_the_environment(self):
        from config import is_production
        with mock.patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
            self.assertTrue(is_production())
        with mock.patch.dict(os.environ, {"RENDER": "true"}, clear=False):
            self.assertTrue(is_production())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(is_production())

    def test_defaults_are_safe(self):
        from config import Config, _flag
        self.assertTrue(Config.SESSION_COOKIE_HTTPONLY)
        self.assertEqual(Config.SESSION_COOKIE_SAMESITE, "Lax")
        self.assertTrue(_flag("SOME_UNSET_FLAG_FOR_TEST", True))        # CSRF_ENABLED defaults to True
        self.assertFalse(_flag("SOME_UNSET_FLAG_FOR_TEST", False))      # debug defaults to False
        self.assertLessEqual(Config.MAX_CONTENT_LENGTH, 1024 * 1024)

    def test_no_secret_is_hard_coded_in_the_python_source(self):
        pattern = re.compile(r"mongodb(\+srv)?://[^\s'\"<>/]+:[^\s'\"<>@]+@", re.I)
        for path in ROOT.rglob("*.py"):
            if "venv" in path.parts or path.name == "test_phase13_14.py":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(pattern.search(text), f"credentials in a connection string: {path}")
            self.assertIsNone(re.search(r"SECRET_KEY\s*=\s*[\"'][A-Za-z0-9]{20,}[\"']", text), f"hard-coded key: {path}")


class TestRateLimit(unittest.TestCase):
    def setUp(self):
        from utils import rate_limit
        self.rl = rate_limit
        rate_limit.reset_all()

    def test_blocks_after_the_limit_and_expires(self):
        for i in range(5):
            self.assertFalse(self.rl.is_blocked("1.2.3.4", "A@x.com", 5, 15, now=100 + i)[0])
            self.rl.record_failure("1.2.3.4", "A@x.com", now=100 + i)
        blocked, wait = self.rl.is_blocked("1.2.3.4", "a@x.com", 5, 15, now=110)          # e-mail is case-insensitive
        self.assertTrue(blocked)
        self.assertGreater(wait, 0)
        self.assertFalse(self.rl.is_blocked("1.2.3.4", "a@x.com", 5, 15, now=100 + 15 * 60 + 10)[0])
        self.assertFalse(self.rl.is_blocked("9.9.9.9", "a@x.com", 5, 15, now=110)[0])      # other address unaffected
        self.assertFalse(self.rl.is_blocked("1.2.3.4", "b@x.com", 5, 15, now=110)[0])      # other account unaffected

    def test_success_clears_the_counter(self):
        for _ in range(4):
            self.rl.record_failure("ip", "a@x.com")
        self.rl.clear("ip", "a@x.com")
        self.assertFalse(self.rl.is_blocked("ip", "a@x.com", 5, 15)[0])


class TestAppSecurity(unittest.TestCase):
    """Uses the Flask test client. No database is needed for any request made here."""

    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    def setUp(self):
        from utils import rate_limit
        rate_limit.reset_all()
        self._csrf_before = self.app.config["CSRF_ENABLED"]
        self.app.config["CSRF_ENABLED"] = False          # the CSRF tests switch it on themselves

    def tearDown(self):
        self.app.config["CSRF_ENABLED"] = self._csrf_before

    def login_as(self, client, role):
        with client.session_transaction() as sess:
            sess["user_id"], sess["name"], sess["role"] = "64b0f0f0f0f0f0f0f0f0f0f0", "Test", role

    def test_csrf_blocks_a_post_without_a_valid_token(self):
        self.app.config["CSRF_ENABLED"] = True
        client = self.app.test_client()
        page = client.get("/login").get_data(as_text=True)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
        self.assertGreater(len(token), 20)
        for data in ({"email": "a@b.co", "password": "x"}, {"email": "a@b.co", "password": "x", "csrf_token": ""},
                     {"email": "a@b.co", "password": "x", "csrf_token": "wrong-token"}):
            response = client.post("/login", data=data)
            self.assertEqual(response.status_code, 400, data)
            self.assertIn("Session expired", response.get_data(as_text=True))
        # a request from a client that never loaded a form (no session token) is refused too
        self.assertEqual(self.app.test_client().post("/login", data={"csrf_token": token}).status_code, 400)

    def test_csrf_accepts_the_right_token_and_the_header_form(self):
        self.app.config["CSRF_ENABLED"] = True
        client = self.app.test_client()
        token = re.search(r'name="csrf_token" value="([^"]+)"', client.get("/login").get_data(as_text=True)).group(1)
        with mock.patch("routes.auth.authenticate_user", return_value=None):
            ok = client.post("/login", data={"email": "a@b.co", "password": "x", "csrf_token": token})
            self.assertEqual(ok.status_code, 200)                                      # got past CSRF, wrong password page
            self.assertIn("Invalid email or password", ok.get_data(as_text=True))
            via_header = client.post("/login", data={"email": "a@b.co", "password": "x"}, headers={"X-CSRF-Token": token})
            self.assertEqual(via_header.status_code, 200)

    def test_every_post_form_in_every_template_carries_a_csrf_field(self):
        for path in sorted((ROOT / "templates").glob("*.html")):
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r"<form\b[^>]*method\s*=\s*[\"']post[\"'][^>]*>(.{0,300})", text, re.I | re.S):
                self.assertIn("csrf_input", match.group(0), f"{path.name}: POST form without csrf_input()")

    def test_no_template_marks_content_as_safe(self):
        for path in (ROOT / "templates").glob("*.html"):
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"\|\s*safe\b", path.name)
            self.assertNotIn("autoescape false", text, path.name)

    def test_security_headers(self):
        response = self.app.test_client().get("/healthz")
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
        self.assertIn("strict-origin", response.headers["Referrer-Policy"])
        self.assertIn("Permissions-Policy", response.headers)

    def test_signed_in_pages_are_not_cached(self):
        client = self.app.test_client()
        self.login_as(client, "ADMIN")
        with mock.patch("routes.admin.analytics.get_platform_stats", return_value=sample_analytics()["stats"]), \
                mock.patch("routes.admin.analytics.get_recent_activity", return_value=[]):
            self.assertEqual(client.get("/admin/dashboard").headers["Cache-Control"], "no-store")

    def test_health_check_is_shallow_by_default_and_deep_on_request(self):
        client = self.app.test_client()
        with mock.patch("app.test_connection", side_effect=AssertionError("shallow check must not touch the database")):
            response = client.get("/healthz")
        self.assertEqual((response.status_code, response.get_json()), (200, {"status": "ok"}))
        with mock.patch("app.test_connection", return_value=(False, "down")):
            deep = client.get("/healthz?deep=1")
        self.assertEqual(deep.status_code, 503)
        with mock.patch("app.test_connection", return_value=(True, "up")):
            self.assertEqual(client.get("/healthz?deep=1").get_json()["database"], "ok")

    def test_error_pages_do_not_leak_details(self):
        client = self.app.test_client()
        response = client.get("/no-such-page")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("Traceback", response.get_data(as_text=True))

    def test_a_server_error_shows_a_friendly_page_not_a_traceback(self):
        self.app.config["PROPAGATE_EXCEPTIONS"] = False
        client = self.app.test_client()
        with mock.patch("app.render_template", side_effect=[RuntimeError("secret database detail"), "<p>500 page</p>"]):
            response = client.get("/")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret database detail", response.get_data(as_text=True))
        self.app.config.pop("PROPAGATE_EXCEPTIONS", None)

    # ---- role-based access to the Phase 13 pages -----------------------------------------------------
    ADMIN_PAGES = ("/admin/dashboard", "/admin/analytics", "/admin/evaluation")

    def test_admin_pages_require_login(self):
        client = self.app.test_client()
        for path in self.ADMIN_PAGES:
            response = client.get(path)
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"])
        self.assertIn("/login", client.post("/admin/evaluation/run").headers["Location"])

    def test_clients_and_freelancers_cannot_open_admin_pages(self):
        for role in ("CLIENT", "FREELANCER"):
            client = self.app.test_client()
            self.login_as(client, role)
            for path in self.ADMIN_PAGES:
                self.assertEqual(client.get(path).status_code, 403, (role, path))
            with mock.patch("routes.admin.evaluation.run_evaluation") as run:
                self.assertEqual(client.post("/admin/evaluation/run").status_code, 403)
                run.assert_not_called()                                  # nothing runs for a non-admin

    def test_the_evaluation_run_is_post_only(self):
        client = self.app.test_client()
        self.login_as(client, "ADMIN")
        self.assertEqual(client.get("/admin/evaluation/run").status_code, 405)


# =============================================================================
# 4. Admin pages render with stubbed data (no database)
# =============================================================================
class TestAdminPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    def setUp(self):
        self._csrf_before = self.app.config["CSRF_ENABLED"]
        self.app.config["CSRF_ENABLED"] = False

    def tearDown(self):
        self.app.config["CSRF_ENABLED"] = self._csrf_before

    def admin(self):
        client = self.app.test_client()
        with client.session_transaction() as sess:
            sess["user_id"], sess["name"], sess["role"] = "64b0f0f0f0f0f0f0f0f0f0f0", "Root Admin", "ADMIN"
        return client

    def test_dashboard_shows_the_real_numbers_it_is_given(self):
        data = sample_analytics(populated=True)
        with mock.patch("routes.admin.analytics.get_platform_stats", return_value=data["stats"]), \
                mock.patch("routes.admin.analytics.get_recent_activity", return_value=data["recent"]):
            page = self.admin().get("/admin/dashboard").get_data(as_text=True)
        for text in ("Registered users", "20", "Not tracked", "Asha registered as a freelancer", "Full analytics"):
            self.assertIn(text, page)
        self.assertNotIn("placeholder", page.lower())

    def test_dashboard_with_an_empty_database_shows_an_empty_state(self):
        data = sample_analytics(populated=False)
        with mock.patch("routes.admin.analytics.get_platform_stats", return_value=data["stats"]), \
                mock.patch("routes.admin.analytics.get_recent_activity", return_value=[]):
            page = self.admin().get("/admin/dashboard").get_data(as_text=True)
        self.assertIn("No activity yet", page)

    def test_database_failure_gives_a_friendly_message(self):
        from pymongo.errors import ServerSelectionTimeoutError
        with mock.patch("routes.admin.analytics.get_platform_stats", side_effect=ServerSelectionTimeoutError("boom secret")):
            response = self.admin().get("/admin/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn("could not be reached", response.get_data(as_text=True))
        self.assertNotIn("boom secret", response.get_data(as_text=True))

    def test_analytics_page_embeds_chart_data_and_handles_empty_and_full(self):
        for populated in (False, True):
            data = sample_analytics(populated)
            with mock.patch("routes.admin.analytics.get_analytics", return_value=data):
                page = self.admin().get("/admin/analytics").get_data(as_text=True)
            for key in ("users", "projectStatus", "applicationStatus", "scoreDistribution", "monthlyActivity", "requiredSkills"):
                self.assertIn(f'data-chart="{key}"', page, key)
            self.assertIn('id="fm-chart-data"', page)
            self.assertIn("chart.js@4.4.3", page)
            self.assertIn("not statistically meaningful", page) if populated else self.assertIn("No applications yet", page)

    def test_analytics_json_is_escaped_inside_the_script_tag(self):
        data = sample_analytics(True)
        data["projects"]["categories"] = [("</script><script>alert(1)</script>", 3)]
        with mock.patch("routes.admin.analytics.get_analytics", return_value=data):
            page = self.admin().get("/admin/analytics").get_data(as_text=True)
        self.assertNotIn("</script><script>alert(1)", page)

    def test_evaluation_page_without_a_report_makes_no_claims(self):
        with mock.patch("routes.admin.evaluation.latest_report", return_value=None):
            page = self.admin().get("/admin/evaluation").get_data(as_text=True)
        self.assertIn("No evaluation has been run yet", page)
        self.assertNotIn("Precision@K", page)

    def test_evaluation_page_shows_a_stored_report_with_its_caveats(self):
        report = sample_report(n_queries=2)
        with mock.patch("routes.admin.evaluation.latest_report", return_value=report):
            page = self.admin().get("/admin/evaluation").get_data(as_text=True)
        for text in ("Precision@K", "not reliable", "proxy labels", "Limitations", "Pooled", "random"):
            self.assertIn(text, page)

    def test_running_an_evaluation_stores_the_report_and_handles_failure(self):
        client = self.admin()
        with mock.patch("routes.admin.evaluation.run_evaluation", return_value={"r": 1}) as run, \
                mock.patch("routes.admin.evaluation.save_report", return_value="id1") as save:
            response = client.post("/admin/evaluation/run")
        self.assertEqual(response.status_code, 302)
        run.assert_called_once()
        save.assert_called_once_with({"r": 1})
        with mock.patch("routes.admin.evaluation.run_evaluation", side_effect=RuntimeError("secret trace")), \
                mock.patch("routes.admin.evaluation.save_report") as save, \
                mock.patch("routes.admin.evaluation.latest_report", return_value=None):
            response = client.post("/admin/evaluation/run", follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("could not be completed", response.get_data(as_text=True))
        self.assertNotIn("secret trace", response.get_data(as_text=True))
        save.assert_not_called()

    def test_admin_navigation_links_exist(self):
        data = sample_analytics()
        with mock.patch("routes.admin.analytics.get_platform_stats", return_value=data["stats"]), \
                mock.patch("routes.admin.analytics.get_recent_activity", return_value=[]):
            page = self.admin().get("/admin/dashboard").get_data(as_text=True)
        for href in ("/admin/analytics", "/admin/evaluation", "/admin/dashboard"):
            self.assertIn(f'href="{href}"', page)

    def test_phase_14_front_end_assets_are_present(self):
        css = (ROOT / "static" / "css" / "style.css").read_text(encoding="utf-8")
        js = (ROOT / "static" / "js" / "script.js").read_text(encoding="utf-8")
        for selector in (".fm-loading", ".fm-field-error", ".fm-admin-shell", ".fm-chart-box", ".fm-kpi", "@media (max-width: 991.98px)"):
            self.assertIn(selector, css, selector)
        self.assertIn("pageshow", js)
        self.assertNotIn("disabled = true", js)          # a disabled submit button would not send its name/value
        self.assertTrue((ROOT / "static" / "js" / "analytics.js").exists())
        base = (ROOT / "templates" / "base.html").read_text(encoding="utf-8")
        self.assertIn("asset_v('css/style.css')", base)
        self.assertIn('name="viewport"', base)


# =============================================================================
# 5. Deployment configuration (no database)
# =============================================================================
class TestDeploymentConfig(unittest.TestCase):
    def read(self, name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_requirements_cover_production(self):
        text = self.read("requirements.txt").lower()
        for package in ("flask", "pymongo", "dnspython", "gunicorn", "scikit-learn", "pandas", "numpy", "python-dotenv"):
            self.assertIn(package, text, package)
        for lower_bound_only in re.findall(r"^(\w[\w-]*)\s*$", text, re.M):
            self.fail(f"unpinned package without any version: {lower_bound_only}")

    def test_render_blueprint(self):
        text = self.read("render.yaml")
        self.assertIn("healthCheckPath: /healthz", text)
        self.assertIn("gunicorn -c gunicorn.conf.py wsgi:app", text)
        self.assertIn("pip install -r requirements.txt", text)
        self.assertRegex(text, r"key: MONGO_URI\s+sync: false")                  # supplied in the dashboard, not the repo
        self.assertRegex(text, r"key: SECRET_KEY\s+generateValue: true")
        self.assertIn("APP_ENV", text)
        self.assertNotRegex(text, r"mongodb(\+srv)?://")

    def test_gunicorn_config_loads_and_binds_to_render_port(self):
        spec = importlib.util.spec_from_file_location("gunicorn_conf_under_test", ROOT / "gunicorn.conf.py")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ, {"PORT": "12345"}, clear=False):
            os.environ.pop("WEB_CONCURRENCY", None)
            spec.loader.exec_module(module)
        self.assertEqual(module.bind, "0.0.0.0:12345")
        self.assertEqual(module.workers, 1)
        self.assertGreaterEqual(module.timeout, 60)

    def test_wsgi_entry_point(self):
        text = self.read("wsgi.py")
        self.assertIn("from app import app", text)

    def test_env_example_has_no_real_values(self):
        text = self.read(".env.example")
        self.assertRegex(text, r"(?m)^SECRET_KEY=\s*$")
        self.assertRegex(text, r"(?m)^ADMIN_PASSWORD=\s*$")
        for variable in ("SECRET_KEY", "MONGO_URI", "MONGO_DB_NAME", "APP_ENV"):
            self.assertIn(variable, text)
        for line in text.splitlines():
            if "mongodb+srv://" in line:
                self.assertTrue(line.lstrip().startswith("#"), "the Atlas example must be a comment")
                self.assertIn("<db-password>", line)

    def test_gitignore_protects_secrets_and_generated_files(self):
        lines = {line.strip() for line in self.read(".gitignore").splitlines()}
        for entry in (".env", ".env.*", "!.env.example", "ml/artifacts/*", "reports/*"):
            self.assertIn(entry, lines, entry)

    def test_no_env_file_ships_with_the_project(self):
        self.assertFalse((ROOT / ".env").exists(), ".env must never be inside the project / ZIP")
        self.assertEqual([p.name for p in ROOT.glob(".env.*") if p.name != ".env.example"], [])

    def test_original_csv_is_unchanged(self):
        digest = hashlib.sha256()
        with open(ROOT / "dataset" / "upwork-jobs.csv", "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), ORIGINAL_CSV_SHA256)

    def test_new_collection_and_indexes_are_registered(self):
        from models.schemas import COLLECTION_NAMES
        self.assertIn("evaluation_reports", COLLECTION_NAMES)
        self.assertIn("evaluation_reports", self.read("utils/init_db.py"))
        for old in ("users", "freelancers", "clients", "projects", "applications", "recommendations", "api_jobs"):
            self.assertIn(old, COLLECTION_NAMES)           # nothing removed

    def test_init_db_never_drops_or_deletes(self):
        source = self.read("utils/init_db.py")
        for forbidden in ("drop_collection", "drop_database", "delete_many", "delete_one", ".drop("):
            self.assertNotIn(forbidden, source, forbidden)

    def test_readme_documents_deployment(self):
        text = self.read("README.md")
        for needle in ("Render", "MONGO_URI", "SECRET_KEY", "gunicorn", "healthz", "Known limitations"):
            self.assertIn(needle, text, needle)


# =============================================================================
# 6. Database-backed: analytics numbers, evaluation run, safety (throw-away DB)
# =============================================================================
class TestAnalyticsAndEvaluationWithDatabase(unittest.TestCase):
    TEST_DB = "freelance_match_test_phase13"

    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from config import Config
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - database tests skipped.")
        cls.Config = Config
        cls.real_db_name = Config.MONGO_DB_NAME
        assert cls.TEST_DB != cls.real_db_name and cls.TEST_DB.startswith("freelance_match_test")
        cls.mongo = dbm.get_client()
        cls.mongo.drop_database(cls.TEST_DB)             # our own temporary database only
        Config.MONGO_DB_NAME = cls.TEST_DB
        cls.db = dbm.get_db()
        assert cls.db.name == cls.TEST_DB
        cls._seed()
        cls.app = get_app()
        cls._csrf_before = cls.app.config["CSRF_ENABLED"]
        cls.app.config["CSRF_ENABLED"] = False            # these tests post forms without a token

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_csrf_before"):
            cls.app.config["CSRF_ENABLED"] = cls._csrf_before
        if hasattr(cls, "Config"):
            cls.Config.MONGO_DB_NAME = cls.real_db_name
            assert cls.TEST_DB.startswith("freelance_match_test") and cls.TEST_DB != cls.real_db_name
            cls.mongo.drop_database(cls.TEST_DB)

    @classmethod
    def _seed(cls):
        from bson import ObjectId
        from utils.security import hash_password
        now = datetime.now(timezone.utc)
        earlier = now - timedelta(days=1)
        oid = ObjectId

        def user(name, role, email):
            return cls.db.users.insert_one({"name": name, "email": email, "role": role, "password_hash": hash_password(PASSWORD),
                                            "created_at": now}).inserted_id

        cls.c1, cls.c2 = user("Cara Client", "CLIENT", "cara@example.com"), user("Carl Client", "CLIENT", "carl@example.com")
        cls.f1, cls.f2, cls.f3 = (user("Fay Free", "FREELANCER", "fay@example.com"), user("Finn Free", "FREELANCER", "finn@example.com"),
                                  user("Faye Free", "FREELANCER", "faye@example.com"))
        cls.admin_id = user("Root Admin", "ADMIN", "admin@example.com")
        profiles = {cls.f1: ["Python", "Flask"], cls.f2: ["Python"], cls.f3: ["Figma", "Illustrator"]}
        for uid, skills in profiles.items():
            cls.db.freelancers.insert_one({"user_id": uid, "professional_title": "Dev", "bio": "", "skills": skills,
                                           "experience_years": 3, "hourly_rate": 25, "category": "Web Development",
                                           "location": "", "availability": "", "portfolio": []})

        def project(title, status, category, skills, owner):
            return cls.db.projects.insert_one({"title": title, "description": f"{title} description", "status": status, "category": category,
                                               "required_skills": skills, "client_id": owner, "budget": 30, "budget_type": "HOURLY",
                                               "created_at": now, "updated_at": now}).inserted_id

        cls.p1 = project("Flask API", "OPEN", "Web Development", ["Python", "Flask"], cls.c1)
        cls.p2 = project("Python scripts", "OPEN", "Web Development", ["python", "MongoDB"], cls.c1)
        cls.p3 = project("Logo", "CLOSED", "Design", ["Figma"], cls.c2)
        cls.p4 = project("Old job", "IN_PROGRESS", "", [], cls.c2)

        def application(project_id, freelancer_id, status):
            cls.db.applications.insert_one({"project_id": project_id, "freelancer_id": freelancer_id, "status": status,
                                            "project_title": "x", "applied_at": now, "created_at": now, "updated_at": now})

        application(cls.p1, cls.f1, "PENDING")
        application(cls.p1, cls.f2, "SHORTLISTED")
        application(cls.p2, cls.f1, "ACCEPTED")
        application(cls.p2, cls.f3, "REJECTED")
        application(cls.p3, cls.f3, "WITHDRAWN")

        def rec(kind, project_id, freelancer_id, score, skills):
            cls.db.recommendations.insert_one({"recommendation_type": kind, "project_id": project_id, "freelancer_id": freelancer_id,
                                               "match_score": score, "matching_skills": skills, "created_at": earlier, "generated_at": earlier})

        rec("client_to_freelancer", cls.p1, cls.f1, 0.9, ["Python", "Flask"])
        rec("client_to_freelancer", cls.p1, cls.f2, 0.5, ["Python"])
        rec("client_to_freelancer", cls.p2, cls.f1, 0.1, ["python"])
        rec("freelancer_to_project", cls.p1, cls.f1, 0.75, ["Python"])
        cls.snapshot = cls._counts()

    @classmethod
    def _counts(cls):
        return {name: cls.db[name].count_documents({}) for name in
                ("users", "freelancers", "clients", "projects", "applications", "recommendations", "api_jobs")}

    def login(self, email):
        client = self.app.test_client()
        self.assertEqual(client.post("/login", data={"email": email, "password": PASSWORD}).status_code, 302)
        return client

    # ---- analytics numbers --------------------------------------------------------------------------
    def test_platform_stats_match_the_seeded_data(self):
        stats = an.get_platform_stats(self.db)
        self.assertEqual((stats["users_total"], stats["freelancers"], stats["clients"], stats["admins"]), (6, 3, 2, 1))
        self.assertEqual(stats["projects_total"], 4)
        self.assertEqual(stats["projects_by_status"], {"OPEN": 2, "IN_PROGRESS": 1, "CLOSED": 1})
        self.assertEqual(stats["projects_active"], 3)
        self.assertIsNone(stats["projects_completed"])
        self.assertFalse(stats["completed_supported"])
        self.assertEqual(stats["applications_total"], 5)
        self.assertEqual(stats["applications_by_status"], {"PENDING": 1, "SHORTLISTED": 1, "ACCEPTED": 1, "REJECTED": 1, "WITHDRAWN": 1})
        self.assertEqual(stats["recommendations_stored"], {"client_to_freelancer": 3, "freelancer_to_project": 1})

    def test_recommendation_stats_and_distribution(self):
        recs = an.get_recommendation_stats(self.db)
        c2f, f2p = recs["client_to_freelancer"], recs["freelancer_to_project"]
        self.assertEqual((c2f["total"], c2f["average"], c2f["highest"], c2f["lowest"]), (3, 0.5, 0.9, 0.1))
        self.assertEqual(c2f["distribution"], [0, 1, 0, 0, 0, 1, 0, 0, 0, 1])
        self.assertEqual((f2p["total"], f2p["average"], f2p["highest"]), (1, 0.75, 0.75))
        self.assertEqual(f2p["distribution"][7], 1)
        self.assertEqual(sum(f2p["distribution"]), 1)
        self.assertEqual((c2f["distinct_projects"], c2f["distinct_freelancers"]), (2, 2))

    def test_a_score_of_exactly_one_lands_in_the_top_bucket(self):
        self.db.recommendations.insert_one({"recommendation_type": "freelancer_to_project", "project_id": self.p4, "freelancer_id": self.f1,
                                            "match_score": 1.0, "matching_skills": [], "created_at": datetime.now(timezone.utc)})
        try:
            self.assertEqual(an.get_recommendation_stats(self.db)["freelancer_to_project"]["distribution"][9], 1)
        finally:
            self.db.recommendations.delete_many({"project_id": self.p4})        # test database only

    def test_skills_are_counted_case_insensitively(self):
        skills = an.get_skill_stats(self.db)
        self.assertEqual(skills["required_by_projects"][0], ("python", 2))
        self.assertIn(("flask", 1), skills["required_by_projects"])
        self.assertEqual(dict(skills["offered_by_freelancers"])["python"], 2)
        matched = dict(skills["matched_in_recommendations"]["client_to_freelancer"])
        self.assertEqual(matched["python"], 3)                 # "Python", "Python", "python"

    def test_categories_group_blank_as_not_set(self):
        categories = dict(an.get_project_distribution(self.db)["categories"])
        self.assertEqual(categories, {"Web Development": 2, "Design": 1, "Not set": 1})

    def test_monthly_activity_counts_this_month(self):
        monthly = an.get_monthly_activity(self.db, 3)
        self.assertEqual(len(monthly["labels"]), 3)
        self.assertEqual((monthly["users"][-1], monthly["projects"][-1], monthly["applications"][-1]), (6, 4, 5))
        self.assertEqual(monthly["users"][:2], [0, 0])
        self.assertEqual(sum(monthly["recommendations"]["client_to_freelancer"]) + sum(monthly["recommendations"]["freelancer_to_project"]), 4)

    def test_conversion_statistics(self):
        conversion = an.get_conversion_stats(self.db)
        self.assertEqual(conversion["applications_total"], 5)
        self.assertEqual(conversion["acceptance_rate"], 0.2)
        self.assertEqual(conversion["shortlist_or_accept_rate"], 0.4)
        self.assertEqual(conversion["withdrawal_rate"], 0.2)
        before = conversion["recommended_before_applying"]
        # pairs with a recommendation stored before the application: (p1,f1) (p1,f2) (p2,f1) c2f; (p1,f1) f2p
        self.assertEqual((before["examined"], before["client_to_freelancer"], before["freelancer_to_project"], before["either"]), (5, 3, 1, 3))
        self.assertEqual(before["either_rate"], 0.6)

    def test_recent_activity_has_no_emails_or_proposals(self):
        events = an.get_recent_activity(self.db, limit=20)
        self.assertTrue(events)
        blob = " ".join(event["text"] for event in events)
        self.assertNotIn("@example.com", blob)
        self.assertNotIn("password", blob.lower())

    def test_empty_collections_give_zeros_not_errors(self):
        empty = self.mongo["freelance_match_test_phase13_empty"]
        try:
            self.assertEqual(an.get_platform_stats(empty)["users_total"], 0)
            self.assertEqual(an.get_recommendation_stats(empty)["client_to_freelancer"]["average"], None)
            self.assertEqual(an.get_skill_stats(empty)["required_by_projects"], [])
            self.assertEqual(an.get_conversion_stats(empty)["recommended_before_applying"], None)
            self.assertEqual(an.get_recent_activity(empty), [])
            self.assertEqual(sum(an.get_monthly_activity(empty, 3)["users"]), 0)
        finally:
            self.mongo.drop_database("freelance_match_test_phase13_empty")

    # ---- admin pages through the real app -------------------------------------------------------------
    def test_admin_sees_real_numbers_and_others_are_refused(self):
        admin = self.login("admin@example.com")
        page = admin.get("/admin/dashboard").get_data(as_text=True)
        self.assertIn("Registered users", page)
        analytics_page = admin.get("/admin/analytics").get_data(as_text=True)
        self.assertIn("Application outcomes", analytics_page)
        self.assertIn('data-chart="applicationStatus"', analytics_page)
        self.assertEqual(admin.get("/admin/evaluation").status_code, 200)
        for email in ("cara@example.com", "fay@example.com"):
            other = self.login(email)
            for path in ("/admin/dashboard", "/admin/analytics", "/admin/evaluation"):
                self.assertEqual(other.get(path).status_code, 403, (email, path))

    # ---- evaluation on seeded data ----------------------------------------------------------------------
    def test_evaluation_run_is_read_only_and_structurally_sound(self):
        before = self._counts()
        project_docs = list(self.db.projects.find({}).sort("_id", 1))
        report = ev.run_evaluation(self.db, load_model=False, ks=(1, 3), max_queries=50)
        self.assertEqual(self._counts(), before)                                    # nothing stored or removed
        self.assertEqual(list(self.db.projects.find({}).sort("_id", 1)), project_docs)
        self.assertFalse(report["text_model"]["used"])                              # honest about the missing TF-IDF model
        self.assertEqual(report["data"]["applications_total"], 5)
        f2p, c2f = report["freelancer_to_project"], report["client_to_freelancer"]
        for direction in (f2p, c2f):
            self.assertIn("positive", direction["labelings"])
            pooled = direction["labelings"]["applied"]["splits"]["pooled"]
            self.assertGreater(pooled["n_queries"], 0)
            self.assertFalse(pooled["reliable"])                                    # a handful of rows can never be "reliable"
            for k in ("1", "3"):
                row = pooled["at_k"][k]
                for metric in ("precision", "recall", "f1", "hit_rate"):
                    self.assertTrue(0.0 <= row[metric] <= 1.0, (metric, row[metric]))
            self.assertTrue(0.0 <= pooled["mrr"] <= 1.0)
        # the two splits partition the labelled queries
        splits = f2p["labelings"]["applied"]["splits"]
        self.assertEqual(splits["evaluation"]["n_queries"] + splits["validation"]["n_queries"], splits["pooled"]["n_queries"])

    def test_evaluation_ranks_applied_projects_even_though_phase_10_would_hide_them(self):
        report = ev.run_evaluation(self.db, load_model=False, ks=(3,), max_queries=50)
        pooled = report["freelancer_to_project"]["labelings"]["applied"]["splits"]["pooled"]
        # f1 (Python, Flask) applied to p1 and p2, both OPEN and skill-matching, so both must be rankable
        self.assertGreater(pooled["at_k"]["3"]["recall"], 0.0)
        self.assertEqual(report["freelancer_to_project"]["relevant_not_rankable"], 1)    # f3's application to the CLOSED project

    def test_a_report_can_be_saved_and_read_back_and_is_append_only(self):
        report = ev.run_evaluation(self.db, load_model=False, ks=(1,), max_queries=10)
        first = ev.save_report(report, self.db)
        second = ev.save_report(report, self.db)
        self.assertNotEqual(first, second)
        self.assertEqual(self.db.evaluation_reports.count_documents({}), 2)
        latest = ev.latest_report(self.db)
        self.assertIn("freelancer_to_project", latest)
        self.assertEqual(self._counts()["recommendations"], self.snapshot["recommendations"])
        self.db.evaluation_reports.delete_many({})                                  # test database only

    def test_the_evaluation_button_works_for_an_admin_end_to_end(self):
        admin = self.login("admin@example.com")
        before = self._counts()
        response = admin.post("/admin/evaluation/run", follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self._counts(), before)
        self.assertEqual(self.db.evaluation_reports.count_documents({}), 1)
        self.assertIn("Precision@K", response.get_data(as_text=True))
        self.db.evaluation_reports.delete_many({})                                  # test database only


class TestRealDataSafety(unittest.TestCase):
    """Reads (never writes) your real database to confirm the original dataset is intact."""

    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from config import Config
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - real-data checks skipped.")
        cls.real = dbm.get_client()[Config.MONGO_DB_NAME]

    def test_api_jobs_still_holds_every_original_record(self):
        count = self.real["api_jobs"].count_documents({})
        if count == 0:
            self.skipTest("api_jobs is empty in this database (not imported here) - nothing to verify.")
        self.assertEqual(count, EXPECTED_API_JOBS)

    def test_the_phase_13_code_does_not_change_counts(self):
        names = ("users", "freelancers", "clients", "projects", "applications", "recommendations", "api_jobs")
        before = {n: self.real[n].count_documents({}) for n in names}
        an.get_analytics(self.real)                                   # read-only aggregations on the real data
        after = {n: self.real[n].count_documents({}) for n in names}
        self.assertEqual(before, after)


class TestFinalHardening(unittest.TestCase):
    """Small checks added at the end of Phase 14 (input limits, credential redaction)."""

    def test_password_name_and_email_have_upper_limits(self):
        from utils.security import MAX_PASSWORD_LENGTH, is_strong_password, validate_registration_input
        self.assertTrue(is_strong_password("a1" * 4)[0])
        self.assertFalse(is_strong_password("a1" * MAX_PASSWORD_LENGTH)[0])
        long_pw = "a1" * MAX_PASSWORD_LENGTH
        errors = validate_registration_input("N" * 101, "x@example.com", long_pw, long_pw, "CLIENT")
        self.assertTrue(any("at most" in e for e in errors))
        self.assertEqual(validate_registration_input("Ann", "ann@example.com", "Passw0rd1", "Passw0rd1", "CLIENT"), [])
        self.assertTrue(validate_registration_input("Ann", "a" * 250 + "@example.com", "Passw0rd1", "Passw0rd1", "CLIENT"))

    def test_mongo_credentials_are_redacted_in_messages(self):
        from utils.db import redact_uri
        redacted = redact_uri("mongodb+srv://alice:s3cretPass@cluster0.abc.mongodb.net/freelance_match?retryWrites=true")
        self.assertNotIn("alice", redacted)
        self.assertNotIn("s3cretPass", redacted)
        self.assertIn("cluster0.abc.mongodb.net", redacted)
        self.assertEqual(redact_uri("mongodb://localhost:27017/x"), "mongodb://localhost:27017/x")
        self.assertEqual(redact_uri(None), "")

    def test_failed_connection_message_never_contains_the_password(self):
        from unittest import mock
        import utils.db as dbm
        from pymongo.errors import ServerSelectionTimeoutError
        client = mock.Mock()
        client.admin.command.side_effect = ServerSelectionTimeoutError("down")
        with mock.patch.object(dbm, "get_client", return_value=client), \
                mock.patch.object(dbm.Config, "MONGO_URI", "mongodb+srv://bob:topsecret@c.mongodb.net/db"):
            ok, message = dbm.test_connection(verbose=False)
        self.assertFalse(ok)
        self.assertNotIn("topsecret", message)
        self.assertNotIn("bob:", message)


if __name__ == "__main__":
    unittest.main()
