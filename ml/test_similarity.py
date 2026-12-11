"""
Phase 8 tests - TF-IDF + cosine similarity.

Run from the project root:

    python -m unittest ml.test_similarity -v

WHAT RUNS WHERE
---------------
* Almost everything uses small SAMPLE data and needs NO MongoDB:
  fitting, dimensions, empty text, cosine range, ranking, self-exclusion,
  top-5 / top-10, save/load, rebuild logic, profile text, existing features.
* TestMongoDBIntegration needs MongoDB with Phase 7 output (ml_processed_jobs).
  It is skipped automatically otherwise. It only READS api_jobs and
  ml_processed_jobs, and writes its model only to a temporary folder.
"""

import io
import json
import os
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from ml.model_utils import (
    ModelNotTrainedError, TfidfModel, get_model, is_model_stale,
    load_model, model_exists, save_model, train_and_save,
)
from ml.profile_text import prepare_profile_text, profile_text_parts
from ml.similarity import (
    batch_top_k, cosine_scores, job_similarity, pairwise_cosine,
    similar_jobs, similar_to_text, top_k,
)
from ml.tfidf_vectorizer import (
    Phase7MissingError, TfidfConfig, fit_tfidf, normalize_text,
)

EXPECTED_API_JOBS = 53058

# Small sample corpus in Phase 7 "processed_text" style. Rows 14 and 15 are
# deliberately empty / missing to prove they do not crash anything.
SAMPLE_TEXTS = [
    "python flask api backend developer mongodb",          # 0
    "python django web developer rest api",                # 1
    "python flask rest api developer",                     # 2
    "logo design branding illustrator graphic designer",   # 3
    "graphic designer logo branding photoshop",            # 4
    "seo expert backlink google ranking",                  # 5
    "seo specialist keyword research google ranking",      # 6
    "video editor tiktok short form content",              # 7
    "react javascript frontend developer",                 # 8
    "c++ embedded developer firmware",                     # 9
    "node.js express api developer javascript",            # 10
    "wordpress website developer elementor",               # 11
    "data entry virtual assistant spreadsheet",            # 12
    "machine learning python tensorflow engineer",         # 13
    "",                                                    # 14 empty
    None,                                                  # 15 missing
]
SAMPLE_CONFIG = TfidfConfig(max_features=1000, ngram_range=(1, 2), min_df=1, max_df=1.0, sublinear_tf=True)

# 15 jobs that all share the word "python" -> lets us test top-5 and top-10.
PYTHON_TEXTS = [f"python project{i} topic{i}" for i in range(15)]


def build_model(texts=SAMPLE_TEXTS, config=SAMPLE_CONFIG):
    vectorizer, matrix = fit_tfidf(texts, config)
    ids = [f"job{i}" for i in range(len(texts))]
    return TfidfModel(vectorizer=vectorizer, matrix=matrix, job_ids=ids,
                      metadata={"format_version": 1, "n_documents": len(texts)})


# ---- tiny in-memory stand-in for a MongoDB database --------------------------
# It has NO write methods at all, so if training ever tried to write to
# MongoDB these tests would fail with AttributeError -> proves it is read-only.
class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, *args, **kwargs):
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(self._docs)


class _FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def count_documents(self, query):
        return len(self.docs)

    def find(self, query=None, projection=None):
        return _FakeCursor(self.docs)


class _FakeDb:
    def __init__(self, processed_docs):
        self._collections = {"ml_processed_jobs": _FakeCollection(processed_docs)}

    def __getitem__(self, name):
        return self._collections.setdefault(name, _FakeCollection([]))


def fake_processed_docs(n=40):
    topics = ["python flask api", "logo design branding", "seo google ranking", "video editor tiktok"]
    return [{"source_id": f"id{i}", "processed_text": f"{topics[i % 4]} job{i % 7} extra{i}",
             "token_count": 6, "preprocessing_version": "1.0"} for i in range(n)]


# =============================================================================
# 1-3. TF-IDF fitting, dimensions, empty text
# =============================================================================
class TestTfidfFitting(unittest.TestCase):
    def test_01_vectorizer_fits_successfully(self):
        vectorizer, matrix = fit_tfidf(SAMPLE_TEXTS, SAMPLE_CONFIG)
        self.assertTrue(hasattr(vectorizer, "vocabulary_"))
        self.assertGreater(len(vectorizer.vocabulary_), 0)
        self.assertTrue(sp.isspmatrix_csr(matrix))               # sparse, not dense
        self.assertEqual(matrix.dtype, np.float32)

    def test_02_matrix_has_correct_dimensions(self):
        vectorizer, matrix = fit_tfidf(SAMPLE_TEXTS, SAMPLE_CONFIG)
        self.assertEqual(matrix.shape, (len(SAMPLE_TEXTS), len(vectorizer.vocabulary_)))

    def test_02b_non_empty_rows_have_unit_length(self):
        _, matrix = fit_tfidf(SAMPLE_TEXTS, SAMPLE_CONFIG)
        norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
        for i, text in enumerate(SAMPLE_TEXTS):
            self.assertAlmostEqual(norms[i], 1.0 if text else 0.0, places=5, msg=f"row {i}")

    def test_03_empty_and_missing_text_do_not_crash(self):
        _, matrix = fit_tfidf(SAMPLE_TEXTS, SAMPLE_CONFIG)
        self.assertEqual(matrix[14].nnz, 0)                      # "" -> all-zero row
        self.assertEqual(matrix[15].nnz, 0)                      # None -> all-zero row
        model = build_model()
        self.assertEqual(similar_jobs(model, 14, k=5), [])       # nothing is similar to nothing
        self.assertEqual(similar_jobs(model, 15, k=5), [])
        for result_list in (similar_jobs(model, 0, k=15),):      # empty rows never appear as results
            self.assertNotIn(14, [r.index for r in result_list])
            self.assertNotIn(15, [r.index for r in result_list])

    def test_03b_all_empty_corpus_gives_clear_error(self):
        with self.assertRaises(ValueError):
            fit_tfidf(["", None, "   "], SAMPLE_CONFIG)

    def test_03c_normalize_text_is_safe(self):
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(normalize_text(float("nan")), "")
        self.assertEqual(normalize_text("  a   b \n c "), "a b c")
        self.assertEqual(normalize_text(123), "123")

    def test_technical_terms_survive_vectorization(self):
        texts = ["c++ developer needed", "c# and .net developer", "node.js and asp.net work", "front-end web3 job"]
        vectorizer, _ = fit_tfidf(texts, SAMPLE_CONFIG)
        for term in ("c++", "c#", ".net", "node.js", "asp.net", "front-end", "web3"):
            self.assertIn(term, vectorizer.vocabulary_)

    def test_tfidf_weights_match_the_textbook_formula(self):
        """Recompute TF-IDF by hand (numpy only) and compare - proves nothing is hard-coded."""
        docs = ["python flask", "python django", "logo design"]
        config = TfidfConfig(max_features=100, ngram_range=(1, 1), min_df=1, max_df=1.0, sublinear_tf=True)
        vectorizer, matrix = fit_tfidf(docs, config)
        n = len(docs)
        df = {"python": 2, "flask": 1, "django": 1, "logo": 1, "design": 1}
        idf = {t: np.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}      # smoothed IDF
        raw = np.array([idf["python"], idf["flask"]])                         # tf = 1 -> 1 + ln(1) = 1
        expected = raw / np.linalg.norm(raw)                                  # L2 normalise
        row = matrix[0].toarray().ravel()
        got = [row[vectorizer.vocabulary_["python"]], row[vectorizer.vocabulary_["flask"]]]
        np.testing.assert_allclose(got, expected, rtol=1e-5)
        # cosine of doc0 and doc1 = only "python" is shared
        d1 = np.array([idf["python"], idf["django"]])
        d1 = d1 / np.linalg.norm(d1)
        expected_cos = expected[0] * d1[0]
        self.assertAlmostEqual(job_similarity(build_model(docs, config), 0, 1), float(expected_cos), places=5)


# =============================================================================
# 4-7. Cosine similarity, ranking, self-exclusion, top-5 / top-10
# =============================================================================
class TestCosineSimilarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def test_04_scores_are_between_0_and_1(self):
        for i in range(self.model.n_documents):
            scores = cosine_scores(self.model.matrix[i], self.model.matrix)
            self.assertEqual(scores.shape, (self.model.n_documents,))
            self.assertTrue(np.all(scores >= 0.0) and np.all(scores <= 1.0), f"row {i}")

    def test_04b_job_is_identical_to_itself(self):
        self.assertAlmostEqual(job_similarity(self.model, 0, 0), 1.0, places=5)
        self.assertEqual(job_similarity(self.model, 0, 3), 0.0)          # python/api vs logo design: no shared words
        self.assertEqual(job_similarity(self.model, 14, 0), 0.0)         # empty text

    def test_04c_pairwise_cosine_matches_the_formula(self):
        a = sp.csr_matrix(np.array([[1.0, 2.0, 0.0, 3.0]]))
        b = sp.csr_matrix(np.array([[2.0, 0.0, 5.0, 1.0]]))
        expected = (1 * 2 + 2 * 0 + 0 * 5 + 3 * 1) / (np.sqrt(1 + 4 + 9) * np.sqrt(4 + 25 + 1))
        self.assertAlmostEqual(pairwise_cosine(a, b), float(expected), places=6)
        self.assertAlmostEqual(pairwise_cosine(a, a), 1.0, places=6)
        self.assertEqual(pairwise_cosine(sp.csr_matrix([[1.0, 0.0]]), sp.csr_matrix([[0.0, 1.0]])), 0.0)
        self.assertEqual(pairwise_cosine(a, sp.csr_matrix((1, 4))), 0.0)  # zero vector

    def test_04d_agrees_with_scikit_learn(self):
        reference = sk_cosine_similarity(self.model.matrix[0], self.model.matrix).ravel()
        ours = cosine_scores(self.model.matrix[0], self.model.matrix)
        np.testing.assert_allclose(ours, reference, atol=1e-5)

    def test_05_similar_jobs_are_ranked_correctly(self):
        results = similar_jobs(self.model, 0, k=5)                # "python flask api backend developer mongodb"
        indices = [r.index for r in results]
        self.assertEqual(indices[0], 2)                           # python flask rest api developer = closest
        self.assertIn(1, indices)                                 # other python/api job also present
        self.assertNotIn(3, indices)                              # logo design is unrelated
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))    # best first
        self.assertGreater(scores[0], scores[1])

    def test_05b_design_and_seo_jobs_find_their_own_kind(self):
        self.assertEqual(similar_jobs(self.model, 3, k=1)[0].index, 4)    # logo <-> logo
        self.assertEqual(similar_jobs(self.model, 5, k=1)[0].index, 6)    # seo  <-> seo

    def test_06_job_is_never_its_own_result(self):
        for i in range(self.model.n_documents):
            self.assertNotIn(i, [r.index for r in similar_jobs(self.model, i, k=50)])
        for i, results in batch_top_k(self.model, range(self.model.n_documents), k=50).items():
            self.assertNotIn(i, [r.index for r in results])

    def test_07_top5_and_top10_retrieval(self):
        model = build_model(PYTHON_TEXTS)
        top5 = similar_jobs(model, 0, k=5)
        top10 = similar_jobs(model, 0, k=10)
        self.assertEqual(len(top5), 5)
        self.assertEqual(len(top10), 10)
        self.assertEqual([r.index for r in top5], [r.index for r in top10][:5])   # top-5 is a prefix of top-10
        self.assertEqual(len(similar_jobs(model, 0, k=100)), 14)                  # k larger than available

    def test_07b_batch_results_equal_single_queries(self):
        batch = batch_top_k(self.model, [0, 3, 5, 13], k=3, chunk_size=2)         # chunk smaller than input
        for i in (0, 3, 5, 13):
            self.assertEqual([(r.index, round(r.score, 6)) for r in batch[i]],
                             [(r.index, round(r.score, 6)) for r in similar_jobs(self.model, i, k=3)])

    def test_08b_no_meaningful_similarity_returns_empty_list(self):
        self.assertEqual(similar_to_text(self.model, "zzzzqq xyzabc"), [])         # unknown words
        self.assertEqual(similar_to_text(self.model, ""), [])
        self.assertEqual(similar_to_text(self.model, None), [])
        self.assertEqual(similar_jobs(self.model, 0, k=5, min_score=0.999), [])    # nothing that close
        self.assertEqual(similar_jobs(self.model, 3, k=5, min_score=0.0)[1:], [])  # only one related job

    def test_text_query_finds_relevant_jobs(self):
        results = similar_to_text(self.model, "seo google ranking", k=2)
        self.assertEqual({r.index for r in results}, {5, 6})

    def test_job_lookup_by_id_and_errors(self):
        self.assertEqual([r.index for r in similar_jobs(self.model, "job0", k=3)],
                         [r.index for r in similar_jobs(self.model, 0, k=3)])
        with self.assertRaises(KeyError):
            similar_jobs(self.model, "no-such-job")
        with self.assertRaises(IndexError):
            similar_jobs(self.model, 999)

    def test_top_k_is_deterministic_on_ties_and_handles_edges(self):
        scores = np.array([0.5, 0.9, 0.5, 0.0, 0.9], dtype=np.float32)
        self.assertEqual(top_k(scores, 3), [(1, np.float32(0.9)), (4, np.float32(0.9)), (0, np.float32(0.5))])
        self.assertEqual(top_k(scores, 0), [])
        self.assertEqual(top_k(np.zeros(4), 5), [])
        self.assertEqual([i for i, _ in top_k(scores, 10, exclude_index=1)], [4, 0, 2])


# =============================================================================
# 8. Saving, loading, rebuilding
# =============================================================================
class TestModelStorage(unittest.TestCase):
    def test_08_model_can_be_saved_and_loaded(self):
        model = build_model()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(model_exists(tmp))
            save_model(model, tmp)
            self.assertTrue(model_exists(tmp))
            loaded = load_model(tmp)
            self.assertEqual(loaded.matrix.shape, model.matrix.shape)
            self.assertEqual((loaded.matrix != model.matrix).nnz, 0)            # identical numbers
            self.assertEqual(loaded.job_ids, model.job_ids)
            self.assertEqual(loaded.vectorizer.vocabulary_, model.vectorizer.vocabulary_)
            query = "python flask api"
            self.assertEqual((loaded.transform(query) != model.transform(query)).nnz, 0)   # same vectors for new text
            self.assertEqual([r.index for r in similar_jobs(loaded, 0, k=5)],
                             [r.index for r in similar_jobs(model, 0, k=5)])

    def test_08c_get_model_loads_once_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_model(build_model(), tmp)
            first = get_model(tmp)
            self.assertIs(get_model(tmp), first)                 # served from memory the 2nd time
            self.assertIsNot(get_model(tmp, reload=True), first)

    def test_08d_missing_or_broken_model_gives_helpful_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelNotTrainedError) as ctx:
                load_model(tmp)
            self.assertIn("train_model.py", str(ctx.exception))
            save_model(build_model(), tmp)
            with open(os.path.join(tmp, "tfidf_vectorizer.joblib"), "wb") as f:
                f.write(b"garbage")
            with self.assertRaises(ModelNotTrainedError):
                load_model(tmp)

    def test_08e_inconsistent_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_model(build_model(), tmp)
            with open(os.path.join(tmp, "job_ids.json"), "w") as f:
                json.dump(["only-one-id"], f)
            with self.assertRaises(ModelNotTrainedError):
                load_model(tmp)


class TestRebuildLogic(unittest.TestCase):
    def test_train_skip_stale_and_force(self):
        db = _FakeDb(fake_processed_docs())
        config = TfidfConfig(max_features=500, ngram_range=(1, 2), min_df=1, max_df=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            model, trained = train_and_save(db, config, artifact_dir=tmp)
            self.assertTrue(trained)
            self.assertEqual(model.n_documents, 40)
            self.assertEqual(model.metadata["n_documents"], 40)

            _, trained = train_and_save(db, config, artifact_dir=tmp)             # nothing changed
            self.assertFalse(trained)
            self.assertEqual(is_model_stale(db, tmp, config), (False, "model is up to date"))

            db["ml_processed_jobs"].docs.append(                                  # Phase 7 data grows
                {"source_id": "id99", "processed_text": "wordpress shopify store", "token_count": 3,
                 "preprocessing_version": "1.0"})
            stale, reason = is_model_stale(db, tmp, config)
            self.assertTrue(stale)
            self.assertIn("changed", reason)
            model, trained = train_and_save(db, config, artifact_dir=tmp)
            self.assertTrue(trained)
            self.assertEqual(model.n_documents, 41)

            _, trained = train_and_save(db, config, artifact_dir=tmp, force=True)  # force always rebuilds
            self.assertTrue(trained)

            changed = TfidfConfig(max_features=400, ngram_range=(1, 1), min_df=1, max_df=1.0)
            self.assertTrue(is_model_stale(db, tmp, changed)[0])                   # new settings -> rebuild

    def test_limit_is_respected(self):
        db = _FakeDb(fake_processed_docs())
        config = TfidfConfig(max_features=500, ngram_range=(1, 1), min_df=1, max_df=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            model, _ = train_and_save(db, config, artifact_dir=tmp, limit=10)
            self.assertEqual(model.n_documents, 10)

    def test_missing_phase7_output_is_reported_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Phase7MissingError) as ctx:
                train_and_save(_FakeDb([]), artifact_dir=tmp)
            self.assertIn("preprocess_dataset.py", str(ctx.exception))
            self.assertFalse(model_exists(tmp))                  # nothing was silently built


# =============================================================================
# 9. Freelancer profile text (uses the REAL freelancer schema from Phases 3-4)
# =============================================================================
REAL_SCHEMA_PROFILE = {
    "user_id": "507f1f77bcf86cd799439011",
    "professional_title": "Python Backend Developer",
    "bio": "I build REST APIs with Flask & MongoDB. See https://github.com/me for my work.",
    "skills": ["Python", "Flask", "MongoDB", "Machine Learning", "C++", "Node.js"],
    "experience_years": 3.5,
    "hourly_rate": 25.0,
    "location": "India",
    "availability": "Full-time",
    "category": "Back-End Development",
    "portfolio": ["https://github.com/me/project-one", "https://example.com/demo"],
    "rating": 0,
    "completed_projects": 0,
}
EMPTY_REGISTRATION_PROFILE = {                     # exactly what Phase 3 creates at registration
    "user_id": "507f1f77bcf86cd799439012", "professional_title": "", "bio": "", "skills": [],
    "experience_years": 0, "hourly_rate": None, "location": "", "availability": "",
    "category": "", "portfolio": [], "rating": 0, "completed_projects": 0,
}


class TestProfileText(unittest.TestCase):
    def test_09_profile_text_from_real_fields(self):
        parts = profile_text_parts(REAL_SCHEMA_PROFILE)
        tokens = parts["text"].split()
        for expected in ("python", "backend", "developer", "flask", "mongodb", "rest", "apis",
                         "back-end", "development", "c++", "node.js"):
            self.assertIn(expected, tokens)
        self.assertIn("machine learning", parts["text"])                 # skill phrase kept in order
        self.assertIn("machine learning", parts["skills"])
        self.assertTrue(parts["has_text"])

    def test_09b_urls_and_non_text_fields_are_left_out(self):
        text = prepare_profile_text(REAL_SCHEMA_PROFILE)
        tokens = text.split()
        for unwanted in ("http", "https", "github", "github.com", "example.com"):    # portfolio/bio URLs removed
            self.assertNotIn(unwanted, tokens)
        for unwanted in ("india", "full-time", "25", "25.0", "507f1f77bcf86cd799439011"):  # location/availability/rate/id
            self.assertNotIn(unwanted, tokens)

    def test_09c_experience_is_returned_as_a_number_not_text(self):
        parts = profile_text_parts(REAL_SCHEMA_PROFILE)
        self.assertEqual(parts["experience_years"], 3.5)
        self.assertNotIn("3.5", parts["text"].split())
        for bad in (None, "abc", -2, float("nan")):
            self.assertIsNone(profile_text_parts({**REAL_SCHEMA_PROFILE, "experience_years": bad})["experience_years"])
        self.assertEqual(profile_text_parts(EMPTY_REGISTRATION_PROFILE)["experience_years"], 0.0)

    def test_09d_empty_or_missing_profiles_do_not_crash(self):
        for profile in (EMPTY_REGISTRATION_PROFILE, {}, None, {"skills": None, "bio": None}):
            parts = profile_text_parts(profile)
            self.assertEqual(parts["text"], "")
            self.assertFalse(parts["has_text"])
        self.assertEqual(prepare_profile_text(None), "")

    def test_09e_forgiving_about_skill_format(self):
        self.assertEqual(profile_text_parts({"skills": "Python, Flask"})["skills"], ["python", "flask"])
        self.assertEqual(profile_text_parts({"skills": ["", "  ", "Docker"]})["skills"], ["docker"])

    def test_09f_nothing_is_invented(self):
        profile = {"professional_title": "Logo Designer", "skills": ["Illustrator"], "bio": "Branding work."}
        text_words = set(prepare_profile_text(profile).split())
        source_words = {"logo", "designer", "illustrator", "branding", "work"}
        self.assertTrue(text_words <= source_words, text_words - source_words)

    def test_09g_profile_text_matches_jobs_end_to_end(self):
        model = build_model()
        profile = {"professional_title": "Python Developer", "skills": ["Python", "Flask"], "category": "Back-End Development"}
        results = similar_to_text(model, prepare_profile_text(profile), k=3)
        self.assertTrue(results)
        self.assertIn(results[0].index, (0, 1, 2))                      # a python/flask job ranks first
        design = {"skills": ["Logo Design", "Photoshop", "Branding"]}
        self.assertIn(similar_to_text(model, prepare_profile_text(design), k=1)[0].index, (3, 4))


# =============================================================================
# 10. api_jobs unchanged (needs MongoDB + Phase 7 output; skipped otherwise)
# =============================================================================
class TestMongoDBIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - integration tests skipped.")
        cls.db = dbm.get_db()
        if cls.db["ml_processed_jobs"].count_documents({}) == 0:
            raise unittest.SkipTest("Phase 7 output missing (ml_processed_jobs is empty). "
                                    "Run: python ml/preprocess_dataset.py")

    def test_10_api_jobs_unchanged_and_training_is_read_only(self):
        from ml.preprocess_dataset import fingerprint_collection
        processed_before = self.db["ml_processed_jobs"].count_documents({})
        users_before = self.db["users"].count_documents({})
        before = fingerprint_collection(self.db["api_jobs"])
        with tempfile.TemporaryDirectory() as tmp:
            model, trained = train_and_save(self.db, artifact_dir=tmp, limit=2000, force=True)
            self.assertTrue(trained)
            self.assertEqual(model.n_documents, min(2000, processed_before))
            self.assertEqual(model.matrix.shape[1], len(model.vectorizer.vocabulary_))
            results = similar_jobs(model, 0, k=5)
            self.assertNotIn(0, [r.index for r in results])
            self.assertTrue(all(0.0 <= r.score <= 1.0 for r in results))
        after = fingerprint_collection(self.db["api_jobs"])
        self.assertEqual(before, after)                                  # every field of every document identical
        self.assertEqual(after[0], EXPECTED_API_JOBS)
        self.assertEqual(self.db["ml_processed_jobs"].count_documents({}), processed_before)
        self.assertEqual(self.db["users"].count_documents({}), users_before)


# =============================================================================
# 11. Existing Phase 1-7 features still work
# =============================================================================
class TestExistingFeaturesStillWork(unittest.TestCase):
    def test_11_phase7_preprocessing_tests_still_pass(self):
        import test_phase7
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(getattr(test_phase7, name))
            for name in ("TestCleaning", "TestTokenizer", "TestDescriptionParsing",
                         "TestSkillExtraction", "TestPreprocessJob"))
        result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
        self.assertGreater(result.testsRun, 0)
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)

    def test_11b_flask_app_and_auth_protection_still_work(self):
        import app as app_module
        flask_app = app_module.app
        self.assertTrue({"auth", "client", "freelancer", "admin", "projects", "freelancers", "jobs"}
                        <= set(flask_app.blueprints))
        client = flask_app.test_client()
        for path in ("/", "/login", "/register"):                        # public pages (Phases 1 & 3)
            self.assertEqual(client.get(path).status_code, 200, path)
        for path in ("/client/dashboard", "/freelancer/dashboard", "/admin/dashboard",
                     "/freelancer/profile", "/client/projects", "/projects/", "/freelancers/", "/jobs/"):
            response = client.get(path)                                  # protected: redirected to login
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"], path)
        self.assertEqual(client.get("/definitely-not-a-page").status_code, 404)

    def test_11c_phase7_pipeline_still_refuses_unsafe_targets(self):
        from ml.preprocess_dataset import run_pipeline
        for bad in ("api_jobs", "users"):
            with self.assertRaises(ValueError):
                run_pipeline(_FakeDb([]), target_name=bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
