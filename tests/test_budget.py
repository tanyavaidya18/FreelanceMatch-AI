"""Phase 23A tests: leakage control, unit separation, intervals, estimator on a synthetic dataset, fallback, routes."""
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.helpers import fresh_db, logged_in_client, make_client, post_json
from ml import budget_model as bm

RAW = ("Need a Python developer to build an API. The project budget is $500 and we pay 25/hr or 3000 USD."
       "Budget: $500Posted On: February 17, 2024 09:09 UTCCategory: Web DevelopmentSkills:Python,     Flask"
       "Skills:        Python,        FlaskCountry: United Statesclick to apply")
RAW_HOURLY = "Looking for a designer.Hourly Range: $10.00-$50.00Posted On: Feb 1, 2024 09:09 UTCCategory: DesignSkills:Figma"


def synthetic(n=240, seed=1):
    rnd = random.Random(seed)
    rows = {"fixed": [], "hourly": []}
    for i in range(n):
        big = rnd.random() < 0.5
        word = "enterprise platform migration architecture" if big else "simple logo flyer tweak"
        text = f"{word} task number {rnd.randint(0, 9)} {'python' if big else 'canva'} work"
        cat = "Web Development" if big else "Design"
        rows["fixed"].append({"text": text, "category": cat, "country": rnd.choice(["USA", "India"]), "n_skills": 2, "n_chars": len(text),
                              "y": (900 if big else 30) * rnd.uniform(0.8, 1.25)})
        rows["hourly"].append({"text": text, "category": cat, "country": rnd.choice(["USA", "India"]), "n_skills": 2, "n_chars": len(text),
                               "y": (60 if big else 12) * rnd.uniform(0.8, 1.25)})
    return {k: pd.DataFrame(v) for k, v in rows.items()}


class LeakageTests(unittest.TestCase):
    def test_no_target_text_survives(self):
        clean = bm.strip_leakage(RAW)
        for needle in ("$", "500", "3000", "25/hr", "usd", "budget:", "Posted On", "Category", "Skills", "click to apply"):
            self.assertNotIn(needle.lower(), clean.lower(), needle)
        self.assertFalse(any(ch.isdigit() for ch in clean), clean)
        self.assertIn("python developer", clean.lower())

    def test_hourly_trailer_removed(self):
        clean = bm.strip_leakage(RAW_HOURLY)
        self.assertNotIn("10.00", clean)
        self.assertNotIn("Hourly Range", clean)

    def test_other_currency_forms(self):
        for t in ("pay 150$ now", "spend 5k€ a month", "rate is 20 per hour", "Rs. 4,000 only", "₹5000"):
            self.assertFalse(any(c.isdigit() for c in bm.strip_leakage(t)), t)

    def test_build_text_has_no_target_columns(self):
        self.assertNotIn("$", bm.build_text("Api", RAW, ["Python"]))
        self.assertEqual(bm.FEATURE_COLUMNS, ["text", "category", "country", "n_skills", "n_chars"])
        self.assertNotIn("y", bm.FEATURE_COLUMNS)


class UnitsAndCleaningTests(unittest.TestCase):
    def test_units_separate(self):
        self.assertEqual(bm.UNITS, {"fixed": "USD", "hourly": "USD/hour"})
        self.assertEqual(set(bm.KINDS), {"fixed", "hourly"})
        self.assertNotEqual(bm.artifact_paths("fixed")[0], bm.artifact_paths("hourly")[0])

    def test_load_frames_never_mixes(self):
        tmp = tempfile.mkdtemp()
        try:
            p = Path(tmp) / "j.csv"
            pd.DataFrame([
                {"title": "A", "description": RAW, "is_hourly": False, "hourly_low": None, "hourly_high": None, "budget": 500, "country": "USA"},
                {"title": "B", "description": RAW_HOURLY, "is_hourly": True, "hourly_low": 10.0, "hourly_high": 50.0, "budget": None, "country": "USA"},
            ]).to_csv(p, index=False)
            f = bm.load_frames(str(p))
            self.assertEqual(list(f["fixed"]["y"]), [500.0])
            self.assertEqual(list(f["hourly"]["y"]), [30.0])
        finally:
            shutil.rmtree(tmp)

    def test_outlier_rule_reports_counts(self):
        df = pd.DataFrame({"y": [1.0, 2.0] + [10.0] * 97 + [1_000_000.0]})
        out, info = bm.clean_target(df, "fixed")
        self.assertEqual(info["excluded_below_minimum"], 2)
        self.assertEqual(info["excluded_above_cap"], 1)
        self.assertEqual(info["rows_used"], len(out))
        self.assertEqual(info["rows_before"], 100)

    def test_metrics_on_both_scales(self):
        m = bm._metrics([10, 100, 1000], [10, 100, 1000])
        self.assertEqual(m["mae_usd"], 0)
        self.assertEqual(m["r2_log"], 1.0)
        self.assertIn("rmse_log", m)


class TrainedEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.orig = bm.ARTIFACT_DIR
        bm.ARTIFACT_DIR = cls.tmp
        bm.clear_cache()
        frames = synthetic()
        cls.reports = {}
        for kind in bm.KINDS:
            pipe, rep = bm.train_kind(frames[kind], kind, fast=True, models=["ridge", "random_forest"])
            bm.save_kind(pipe, rep)
            cls.reports[kind] = rep

    @classmethod
    def tearDownClass(cls):
        bm.ARTIFACT_DIR = cls.orig
        bm.clear_cache()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        fresh_db()

    def test_report_has_baseline_and_both_scales(self):
        r = self.reports["fixed"]
        self.assertIn("baseline_median", r)
        for key in ("mae_usd", "rmse_usd", "r2_usd", "mae_log", "r2_log"):
            self.assertIn(key, r["final_test"])
        self.assertTrue(r["beats_baseline_on_mae"])

    def test_interval_logic(self):
        from services import budget_service as bs
        e = bs.estimate("Enterprise platform migration architecture", "enterprise platform", ["python"], "FIXED", "Web Development", "USA")
        self.assertTrue(e["available"])
        self.assertLessEqual(e["low"], e["mid"])
        self.assertLessEqual(e["mid"], e["high"])
        self.assertEqual(e["unit"], "USD")
        self.assertLessEqual(self.reports["fixed"]["interval"]["log_q10"], 0.0 + 1e-9)
        self.assertGreaterEqual(self.reports["fixed"]["interval"]["log_q90"], -1e-9)

    def test_estimate_reflects_signal_and_units(self):
        from services import budget_service as bs
        big = bs.estimate("enterprise platform migration architecture", "", ["python"], "FIXED", "Web Development", "USA")
        small = bs.estimate("simple logo flyer tweak", "", ["canva"], "FIXED", "Design", "USA")
        self.assertGreater(big["mid"], small["mid"] * 3)
        hourly = bs.estimate("enterprise platform migration architecture", "", ["python"], "HOURLY", "Web Development", "USA")
        self.assertEqual(hourly["unit"], "USD/hour")
        self.assertLess(hourly["mid"], big["mid"])
        for k in ("low", "mid", "high", "unit", "display_currency", "converted", "model", "confidence_note", "limitations", "available"):
            self.assertIn(k, big)
        self.assertEqual(big["converted"]["currency"], "INR")
        self.assertIn("rate_note", big["converted"])

    def test_budget_in_description_is_ignored(self):
        from services import budget_service as bs
        a = bs.estimate("simple logo flyer tweak", "Plain text.", [], "FIXED", "Design", "USA")
        b = bs.estimate("simple logo flyer tweak", "Plain text. Budget: $99999 USD 99999$", [], "FIXED", "Design", "USA")
        self.assertEqual(a["mid"], b["mid"])

    def test_report_persistence(self):
        from services import budget_service as bs
        bs.save_budget_report({"kinds": {"fixed": {"unit": "USD"}}})
        self.assertEqual(bs.latest_budget_report()["kind"], "budget")


class FallbackTests(unittest.TestCase):
    def setUp(self):
        fresh_db()
        self.orig = bm.ARTIFACT_DIR
        self.tmp = Path(tempfile.mkdtemp())
        bm.ARTIFACT_DIR = self.tmp
        bm.clear_cache()

    def tearDown(self):
        bm.ARTIFACT_DIR = self.orig
        bm.clear_cache()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_graceful_fallback(self):
        from services import budget_service as bs
        e = bs.estimate("Anything", "text", [], "HOURLY")
        self.assertFalse(e["available"])
        self.assertEqual(e["model"], "baseline statistic")
        self.assertEqual(e["unit"], "USD/hour")
        self.assertLessEqual(e["low"], e["mid"] <= e["high"] and e["mid"])
        self.assertTrue(any("baseline" in x.lower() for x in e["limitations"]))

    def test_category_median_fallback(self):
        from services import budget_service as bs
        (self.tmp / "budget_fixed.joblib").write_bytes(b"garbage")
        (self.tmp / "budget_fixed_meta.json").write_text('{"category_medians": {"Design": 40.0}, "overall_median": 100.0, "interval": {"log_q10": -1, "log_q90": 1}}')
        bm.clear_cache()
        e = bs.estimate("x", "y", [], "FIXED", "Design")
        self.assertFalse(e["available"])
        self.assertEqual(e["mid"], 40.0)


class RouteTests(unittest.TestCase):
    def setUp(self):
        fresh_db()

    def test_auth_and_roles(self):
        anon = make_client()
        self.assertIn(anon.get("/budget/").status_code, (302, 401))
        self.assertIn(anon.post("/budget/api/estimate", json={}).status_code, (302, 400, 401, 403))
        for role in ("CLIENT", "FREELANCER"):
            c, _ = logged_in_client(role, f"{role}@example.com", role)
            r = c.get("/budget/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("Budget Estimator", r.get_data(as_text=True))

    def test_estimate_api_csrf_validation_and_ratelimit(self):
        c, _ = logged_in_client("F", "f@example.com", "FREELANCER")
        self.assertIn(c.post("/budget/api/estimate", json={"title": "x"}).status_code, (400, 403))
        self.assertEqual(post_json(c, "/budget/api/estimate", {}).status_code, 400)
        r = post_json(c, "/budget/api/estimate", {"title": "Build website", "description": "d", "skills": "html, css", "project_type": "bogus"})
        self.assertEqual(r.status_code, 200)
        est = r.get_json()["estimate"]
        self.assertIn("limitations", est)
        self.assertEqual(est["unit"], "USD")
        codes = {post_json(c, "/budget/api/estimate", {"title": "t"}).status_code for _ in range(35)}
        self.assertIn(429, codes)


if __name__ == "__main__":
    unittest.main()
