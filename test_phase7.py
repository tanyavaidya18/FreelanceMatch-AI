"""
Phase 7 tests - ML data preprocessing.

Run from the project root:

    python -m unittest test_phase7 -v

TWO KINDS OF TESTS
------------------
1. Pure tests (no MongoDB needed) - requirement 4, 5, 6, 9:
   cleaning, missing values, duplicate keys, skill extraction, on sample strings.
2. MongoDB tests (skipped automatically if MongoDB is not running) -
   requirement 1, 2, 3, 7, 8:
   connection, api_jobs == 53,058, api_jobs unchanged, results saved,
   re-running creates no duplicates.

SAFETY
------
The MongoDB tests NEVER write to `api_jobs` or to your real `ml_processed_jobs`.
They write only to temporary collections named `ml_test_*`, which they delete
at the end. api_jobs is only read.
"""

import os
import re
import unittest

from ml.preprocessing import (
    clean_text, tokenize, split_description, parse_trailer,
    make_dedupe_key, preprocess_job,
)
from ml.skill_extractor import extract_skills, SKILL_DICTIONARY

EXPECTED_API_JOBS = 53058
TEST_TARGET = "ml_test_processed_jobs"
TEST_DRY_TARGET = "ml_test_dry_run"
SAMPLE_SIZE = 2000
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "upwork-jobs.csv")

# A description in the REAL format used by the dataset (trailer glued on, skills block repeated).
RAW_FIXTURE = (
    "We\u2019re looking for a Python &amp; Flask developer to build an API.\xa0\xa0"
    "See https://example.com/spec for details.We\u2019ll use MongoDB."
    "Budget: $500Posted On: February 17, 2024 09:09 UTC"
    "Category: Web DevelopmentSkills:Python,     Flask,     MongoDB,     PythonSkills:        "
    "Python,     Flask,     MongoDB,     PythonCountry: Indiaclick to apply"
)


# ===========================================================================
# PURE TESTS (no MongoDB)
# ===========================================================================
class TestCleaning(unittest.TestCase):
    def test_entities_urls_html_whitespace_and_lowercase(self):
        text = "Build &amp; test <b>APIs</b>\xa0\xa0 see https://example.com/x now, mail me@x.com"
        self.assertEqual(clean_text(text), "build & test apis see now, mail")

    def test_missing_and_empty_values_become_empty_string(self):
        for value in (None, "", "   ", float("nan")):
            self.assertEqual(clean_text(value), "")

    def test_glued_sentences_are_separated_but_tech_names_survive(self):
        self.assertIn("leads. we", clean_text("generated leads.We'll start"))
        cleaned = clean_text("Built with Node.JS and ASP.NET and Vue.js")
        for name in ("node.js", "asp.net", "vue.js"):
            self.assertIn(name, cleaned)


class TestTokenizer(unittest.TestCase):
    def test_technical_terms_are_preserved(self):
        tokens = tokenize(clean_text("Need c++ and c# with .NET, node.js, asp.net, front-end and web3"))
        for term in ("c++", "c#", ".net", "node.js", "asp.net", "front-end", "web3"):
            self.assertIn(term, tokens)

    def test_stop_words_numbers_and_single_letters_removed(self):
        self.assertEqual(tokenize(clean_text("We need 5+ years of Python and a 2 x b")),
                         ["need", "years", "python"])

    def test_go_is_not_treated_as_a_stop_word(self):
        self.assertIn("go", tokenize("go developer"))


class TestDescriptionParsing(unittest.TestCase):
    def test_split_and_parse_real_format(self):
        body, trailer = split_description(RAW_FIXTURE)
        self.assertTrue(body.endswith("We\u2019ll use MongoDB."))
        self.assertNotIn("Budget:", body)
        category, listed = parse_trailer(trailer)
        self.assertEqual(category, "Web Development")
        self.assertEqual(listed, ["Python", "Flask", "MongoDB"])      # repeated block + duplicate removed

    def test_single_value_hourly_rate_marker_is_split_off(self):
        body, trailer = split_description("Great job.Hourly Range: $4.00Posted On: February 19, 2024 00:45 UTCCategory: SEO")
        self.assertEqual(body, "Great job.")
        self.assertEqual(parse_trailer(trailer), ("SEO", []))

    def test_clients_own_budget_text_is_kept(self):
        body, _ = split_description("Pay is fixed. Budget: 1000 total.Budget: $1,000Posted On: February 18, 2024 09:17 UTC")
        self.assertIn("Budget: 1000 total.", body)

    def test_no_trailer_means_nothing_is_invented(self):
        body, trailer = split_description("Just a plain description")
        self.assertEqual((body, trailer), ("Just a plain description", ""))
        self.assertEqual(parse_trailer(trailer), (None, []))

    def test_missing_skills_label(self):
        _, trailer = split_description("Text.Posted On: February 17, 2024 09:07 UTCCategory: SEOCountry: Portugalclick to apply")
        self.assertEqual(parse_trailer(trailer), ("SEO", []))


class TestSkillExtraction(unittest.TestCase):
    def test_finds_skills_actually_in_text(self):
        skills = extract_skills(clean_text("Python, Flask and MongoDB with React and Node.js; also SQL and Docker."))
        for s in ("Python", "Flask", "MongoDB", "React", "Node.js", "SQL", "Docker"):
            self.assertIn(s, skills)

    def test_symbol_languages(self):
        skills = extract_skills(clean_text("Experienced in C++ and C# and .NET core"))
        for s in ("C++", "C#", ".NET"):
            self.assertIn(s, skills)

    def test_longer_words_do_not_trigger_shorter_skills(self):
        skills = extract_skills(clean_text("JavaScript and MySQL and PostgreSQL"))
        self.assertIn("JavaScript", skills)
        self.assertNotIn("Java", skills)
        self.assertNotIn("SQL", skills)
        self.assertIn("MySQL", skills)

    def test_ambiguous_english_words_are_not_skills(self):
        for sentence in ("You will excel at communication", "Go ahead and react to feedback",
                         "swift delivery needed", "we are rust free", "automated, agile, and secure",
                         "add 150 ml and 75 ml of water"):
            self.assertEqual(extract_skills(clean_text(sentence)), [], sentence)

    def test_ml_and_ai_abbreviations(self):
        self.assertEqual(extract_skills("ai/ml engineer"), ["Artificial Intelligence", "Machine Learning"])

    def test_no_invented_skills(self):
        self.assertEqual(extract_skills(clean_text("Looking for a friendly virtual assistant for scheduling")), [])
        self.assertEqual(extract_skills(""), [])
        self.assertEqual(extract_skills(None), [])

    def test_dictionary_is_consistent(self):
        # every skill has at least one lower-case alias
        for skill, aliases in SKILL_DICTIONARY.items():
            self.assertTrue(aliases, skill)
            for alias in aliases:
                self.assertEqual(alias, alias.lower(), skill)


class TestPreprocessJob(unittest.TestCase):
    def _doc(self, **kw):
        doc = {"_id": 1, "external_id": "https://x/1", "source_url": "https://x/1",
               "title": "Python Flask developer", "description": RAW_FIXTURE, "location": "India",
               "is_hourly": False, "budget": 500.0, "hourly_low": float("nan"),
               "hourly_high": float("nan"), "published_date": "2024-02-17 09:09:54+00:00"}
        doc.update(kw)
        return doc

    def test_full_record(self):
        result = preprocess_job(self._doc())
        self.assertEqual(result.status, "ok")
        r = result.record
        self.assertEqual(r["title"], "python flask developer")
        self.assertEqual(r["country"], "India")
        self.assertEqual(r["job_type"], "FIXED")
        self.assertEqual(r["budget"], 500.0)
        self.assertIsNone(r["hourly_low"])                      # NaN -> None, not 'nan'
        self.assertEqual(r["category"], "Web Development")
        self.assertEqual(r["category_source"], "posting_text")
        self.assertEqual(r["listed_skills"], ["Python", "Flask", "MongoDB"])
        for s in ("Python", "Flask", "MongoDB"):
            self.assertIn(s, r["extracted_skills"])
        self.assertNotIn("budget:", r["cleaned_description"])   # trailer removed from text
        self.assertNotIn("http", r["processed_text"])
        self.assertNotIn(" the ", f" {r['processed_text']} ")    # stop words gone
        self.assertEqual(r["published_date"].year, 2024)
        self.assertIsInstance(r["budget"], float)               # plain Python types

    def test_job_type_mapping_is_not_guessed(self):
        self.assertEqual(preprocess_job(self._doc(is_hourly=True)).record["job_type"], "HOURLY")
        self.assertIsNone(preprocess_job(self._doc(is_hourly=float("nan"))).record["job_type"])
        self.assertIsNone(preprocess_job(self._doc(is_hourly=None)).record["job_type"])

    def test_missing_country_and_date_stay_missing(self):
        r = preprocess_job(self._doc(location=None, published_date=None)).record
        self.assertIsNone(r["country"])
        self.assertIsNone(r["published_date"])

    def test_empty_records_are_rejected(self):
        for title, desc in ((None, None), ("", ""), ("   ", "  "), (float("nan"), float("nan"))):
            self.assertEqual(preprocess_job(self._doc(title=title, description=desc)).status, "empty")

    def test_too_short_records_are_rejected(self):
        self.assertEqual(preprocess_job(self._doc(title="hi", description="ok")).status, "too_short")

    def test_missing_description_is_handled(self):
        result = preprocess_job(self._doc(title="Python Flask developer needed", description=None))
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.record["extracted_skills"], ["Flask", "Python"])
        self.assertIsNone(result.record["category"])

    def test_category_absent_means_none(self):
        r = preprocess_job(self._doc(description="Need python flask help with api work today")).record
        self.assertIsNone(r["category"])
        self.assertIsNone(r["category_source"])
        self.assertEqual(r["listed_skills"], [])

    def test_duplicate_detection_key(self):
        a = preprocess_job(self._doc()).dedupe_key
        # same text, different timestamp/case/punctuation/spaces in the trailer + title -> duplicate
        other = RAW_FIXTURE.replace("February 17, 2024 09:09", "March 1, 2024 10:10").replace("Budget: $500", "Budget: $900")
        b = preprocess_job(self._doc(title="PYTHON  Flask developer!!", description=other)).dedupe_key
        self.assertEqual(a, b)
        # different text -> not a duplicate
        c = preprocess_job(self._doc(description=RAW_FIXTURE.replace("MongoDB.", "PostgreSQL."))).dedupe_key
        self.assertNotEqual(a, c)
        # same title only -> NOT a duplicate
        d = preprocess_job(self._doc(description="Completely different job text about logo design work")).dedupe_key
        self.assertNotEqual(a, d)

    def test_key_function_is_deterministic(self):
        self.assertEqual(make_dedupe_key(["a"], ["b"]), make_dedupe_key(["a"], ["b"]))


# ===========================================================================
# MONGODB TESTS (skipped automatically if MongoDB is not running)
# ===========================================================================
class TestWithMongoDB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from ml.preprocess_dataset import fingerprint_collection, run_pipeline

        cls.dbm = dbm
        ok, message = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - MongoDB tests skipped.")
        cls.db = dbm.get_db()
        cls.run_pipeline = staticmethod(run_pipeline)
        cls.connection_ok = ok

        for name in (TEST_TARGET, TEST_DRY_TARGET):          # only our own temp collections
            assert name.startswith("ml_test_")
            cls.db.drop_collection(name)

        cls.fp_before = fingerprint_collection(cls.db["api_jobs"])
        cls.stats1 = run_pipeline(cls.db, target_name=TEST_TARGET, limit=SAMPLE_SIZE)
        cls.count_after_run1 = cls.db[TEST_TARGET].count_documents({})
        cls.stats2 = run_pipeline(cls.db, target_name=TEST_TARGET, limit=SAMPLE_SIZE)   # re-run
        cls.count_after_run2 = cls.db[TEST_TARGET].count_documents({})
        cls.fp_after = fingerprint_collection(cls.db["api_jobs"])

    @classmethod
    def tearDownClass(cls):
        db = getattr(cls, "db", None)
        if db is not None:
            for name in (TEST_TARGET, TEST_DRY_TARGET):
                assert name.startswith("ml_test_")
                db.drop_collection(name)

    # 1 ---------------------------------------------------------------------
    def test_01_mongodb_connection_works(self):
        ok, _ = self.dbm.test_connection(verbose=False)
        self.assertTrue(ok)

    # 2 ---------------------------------------------------------------------
    def test_02_api_jobs_has_exactly_53058_records(self):
        self.assertEqual(self.db["api_jobs"].count_documents({}), EXPECTED_API_JOBS)

    # 3 ---------------------------------------------------------------------
    def test_03_api_jobs_not_modified_by_preprocessing(self):
        self.assertEqual(self.fp_before, self.fp_after)
        self.assertEqual(self.fp_after[0], EXPECTED_API_JOBS)

    def test_03b_api_jobs_still_matches_original_csv(self):
        if not os.path.exists(CSV_PATH):
            self.skipTest("CSV not found")
        import pandas as pd
        df = pd.read_csv(CSV_PATH)
        csv_rows = {r.link: (r.title, r.description) for r in df.itertuples()}
        mongo_rows = {d["external_id"]: (d["title"], d["description"])
                      for d in self.db["api_jobs"].find({}, {"external_id": 1, "title": 1, "description": 1})}
        self.assertEqual(len(csv_rows), len(mongo_rows))
        self.assertEqual(csv_rows, mongo_rows)

    # 7 ---------------------------------------------------------------------
    def test_07_processed_documents_are_saved(self):
        target = self.db[TEST_TARGET]
        self.assertGreater(self.stats1["processed"], 0)
        self.assertEqual(self.count_after_run1, self.stats1["processed"])
        self.assertEqual(self.stats1["db_inserted"], self.stats1["processed"])
        required = {"source_id", "external_id", "title", "cleaned_description", "processed_text",
                    "extracted_skills", "listed_skills", "category", "country", "job_type",
                    "budget", "hourly_low", "hourly_high", "published_date", "created_at"}
        docs = list(target.find({}).limit(200))
        for doc in docs:
            self.assertTrue(required.issubset(doc.keys()), required - set(doc.keys()))
        ids = [d["source_id"] for d in docs]
        self.assertEqual(self.db["api_jobs"].count_documents({"_id": {"$in": ids}}), len(ids))

    def test_07b_extracted_skills_are_not_invented(self):
        for doc in self.db[TEST_TARGET].find({}).limit(500):
            for skill in doc["extracted_skills"]:
                self.assertIn(skill, SKILL_DICTIONARY)
            self.assertEqual(extract_skills(f"{doc['title']} . {doc['cleaned_description']}"),
                             doc["extracted_skills"])
            raw = self.db["api_jobs"].find_one({"_id": doc["source_id"]})["description"]
            raw_norm = re.sub(r"\s+", " ", raw)
            for listed in doc["listed_skills"]:
                self.assertIn(listed, raw_norm)               # copied from the posting, not made up

    # 8 ---------------------------------------------------------------------
    def test_08_rerun_does_not_create_duplicates(self):
        self.assertEqual(self.count_after_run2, self.count_after_run1)
        self.assertEqual(self.stats2["db_inserted"], 0)
        self.assertEqual(self.stats2["db_updated"], 0)
        self.assertEqual(self.stats2["db_unchanged"], self.stats2["processed"])
        dupes = list(self.db[TEST_TARGET].aggregate([
            {"$group": {"_id": "$source_id", "n": {"$sum": 1}}},
            {"$match": {"n": {"$gt": 1}}}, {"$limit": 1}]))
        self.assertEqual(dupes, [])

    # safety -----------------------------------------------------------------
    def test_09_pipeline_refuses_unsafe_targets(self):
        for bad in ("api_jobs", "users", "projects", "freelancers"):
            with self.assertRaises(ValueError):
                self.run_pipeline(self.db, target_name=bad, limit=1)

    def test_10_dry_run_writes_nothing(self):
        stats = self.run_pipeline(self.db, target_name=TEST_DRY_TARGET, limit=100, dry_run=True)
        self.assertGreater(stats["processed"], 0)
        self.assertEqual(self.db[TEST_DRY_TARGET].count_documents({}), 0)

    def test_11_real_ml_processed_jobs_has_no_duplicates_if_present(self):
        real = self.db["ml_processed_jobs"]
        total = real.count_documents({})
        if total == 0:
            self.skipTest("ml_processed_jobs is empty - run: python ml/preprocess_dataset.py")
        self.assertLessEqual(total, EXPECTED_API_JOBS)
        dupes = list(real.aggregate([
            {"$group": {"_id": "$source_id", "n": {"$sum": 1}}},
            {"$match": {"n": {"$gt": 1}}}, {"$limit": 1}]))
        self.assertEqual(dupes, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
