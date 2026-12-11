"""Phase 16 tests: embeddings, caching, chunked top-k, hybrid scoring, personalisation, cold start, routes, metrics.
No network, no real model download: the sentence-transformers path uses a fake model object; LSA runs for real on a
small synthetic corpus; MongoDB is mongomock (tests.helpers)."""

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
from bson import ObjectId
from sklearn.feature_extraction.text import TfidfVectorizer

from tests.helpers import create_admin, fresh_db, logged_in_client, make_client, post_json, register  # noqa: E402

from config import Config                                   # noqa: E402
from ml import embeddings as emb                            # noqa: E402
from ml import evaluate_semantic as ev                      # noqa: E402
from ml.model_utils import TfidfModel                       # noqa: E402
from services import hybrid_service as hs                   # noqa: E402

WEB = ["django flask python backend api rest database", "python flask web backend server postgres",
       "web developer django python api website", "backend python api server rest flask"]
DESIGN = ["logo design branding illustrator photoshop graphic", "graphic designer photoshop poster branding logo",
          "illustrator vector logo design creative", "branding identity design logo graphic creative"]


def corpus(n=40):
    texts = []
    for i in range(n):
        base = (WEB if i % 2 == 0 else DESIGN)[i // 2 % 4]
        texts.append(base + f" extra{i % 5}")
    return texts


class FakeST:
    """Stands in for a SentenceTransformer: deterministic hash-bag vectors, counts calls."""
    def __init__(self):
        self.calls = 0

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
        self.calls += 1
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % 16] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


def fitted_lsa(dim=8):
    lsa = emb.LSAEmbedder(n_components=dim)
    lsa.fit(corpus())
    return lsa


class EmbedderTests(unittest.TestCase):
    def setUp(self):
        emb.reset_embedders()

    def tearDown(self):
        emb.reset_embedders()

    def test_sentence_transformer_with_mocked_model(self):
        fake = FakeST()
        e = emb.SentenceTransformerEmbedder(model=fake)
        v = e.embed(["python flask api", "", "logo design"])
        self.assertEqual(e.backend, "sentence-transformers")
        self.assertEqual(v.shape, (3, 16))
        self.assertAlmostEqual(float(np.linalg.norm(v[0])), 1.0, places=5)
        self.assertEqual(float(np.linalg.norm(v[1])), 0.0)             # empty text -> zero vector
        e.embed(["x"])
        self.assertEqual(fake.calls, 2)                                # model object reused, never reloaded

    def test_st_unavailable_without_package_or_download(self):
        e = emb.SentenceTransformerEmbedder()
        try:
            import sentence_transformers  # noqa: F401
            self.skipTest("sentence-transformers installed here")
        except ImportError:
            pass
        with self.assertRaises(emb.EmbeddingUnavailable):
            e.embed(["x"])
        self.assertIsNone(emb.get_embedder("sentence-transformers"))   # never raises

    def test_registry_returns_registered_and_auto_falls_back(self):
        lsa = fitted_lsa()
        emb.register_embedder(lsa)
        self.assertIs(emb.get_embedder("lsa"), lsa)
        self.assertIs(emb.get_embedder("auto"), lsa)                   # auto: ST missing -> LSA
        st = emb.SentenceTransformerEmbedder(model=FakeST())
        emb.register_embedder(st)
        self.assertIs(emb.get_embedder("auto"), st)                    # auto prefers ST when usable
        self.assertEqual(emb.get_embedder("sentence-transformers").backend, "sentence-transformers")

    def test_disabled_returns_none(self):
        emb.register_embedder(fitted_lsa())
        old = Config.SEMANTIC_ENABLED
        Config.SEMANTIC_ENABLED = False
        try:
            self.assertIsNone(emb.get_embedder("lsa"))
        finally:
            Config.SEMANTIC_ENABLED = old

    def test_lsa_semantics_and_roundtrip(self):
        lsa = fitted_lsa()
        v = lsa.embed(["python flask backend", "python django api", "logo branding design", "zzzunknown"])
        self.assertEqual(lsa.backend, "lsa")
        self.assertGreater(float(v[0] @ v[1]), float(v[0] @ v[2]) + 0.3)     # same topic closer than other topic
        self.assertEqual(float(np.linalg.norm(v[3])), 0.0)                  # no known word -> zero vector
        d = tempfile.mkdtemp()
        try:
            lsa.save(d)
            again = emb.LSAEmbedder.load(d)
            np.testing.assert_allclose(again.embed(["python flask backend"]), v[:1], atol=1e-5)
            with self.assertRaises(emb.EmbeddingUnavailable):
                emb.LSAEmbedder.load(os.path.join(d, "nope"))
        finally:
            shutil.rmtree(d)

    def test_unfitted_lsa_raises(self):
        with self.assertRaises(emb.EmbeddingUnavailable):
            emb.LSAEmbedder().embed(["x"])


class StoreAndTopKTests(unittest.TestCase):
    def test_store_roundtrip_memmap_float16(self):
        d = tempfile.mkdtemp()
        try:
            m = emb.l2_normalize(np.random.default_rng(0).normal(size=(50, 8))).astype(np.float16)
            emb.EmbeddingStore.save(m, [f"id{i}" for i in range(50)], {"id_kind": "source_id"}, "lsa", d)
            store = emb.EmbeddingStore.load("lsa", d)
            self.assertIsInstance(store.matrix, np.memmap)
            self.assertEqual(store.matrix.dtype, np.float16)
            self.assertEqual(store.meta["backend"], "lsa")
            self.assertEqual(store.index_of("id7"), 7)
            with self.assertRaises(emb.EmbeddingUnavailable):
                emb.EmbeddingStore.load("sentence-transformers", d)      # nothing built for that backend
        finally:
            shutil.rmtree(d)

    def test_chunked_topk_equals_bruteforce(self):
        rng = np.random.default_rng(1)
        m = emb.l2_normalize(rng.normal(size=(1000, 12))).astype(np.float32)
        q = emb.l2_normalize(rng.normal(size=(5, 12)))
        idx, sc = emb.batch_top_k(m, q, k=10, chunk=77)
        brute = q @ m.T
        for i in range(5):
            expect = np.argsort(-brute[i])[:10]
            self.assertEqual(list(idx[i]), list(expect))
            np.testing.assert_allclose(sc[i], brute[i][expect], atol=1e-5)
        one_i, one_s = emb.top_k_chunked(m, q[0], k=3, chunk=100, exclude={int(idx[0][0])})
        self.assertNotIn(int(idx[0][0]), list(one_i))
        self.assertEqual(list(one_i), list(np.argsort(-brute[0])[1:4]))

    def test_topk_more_than_rows(self):
        m = emb.l2_normalize(np.eye(3, 4))
        idx, _ = emb.top_k_chunked(m, m[0], k=10)
        self.assertEqual(len(idx), 3)


class CacheTests(unittest.TestCase):
    def test_cache_hit_miss_and_hash_invalidation(self):
        db = fresh_db()
        fake = FakeST()
        e = emb.SentenceTransformerEmbedder(model=fake)
        v1, s1 = emb.cached_embeddings(db, e, "project", [("a", "python flask"), ("b", "logo design")])
        self.assertEqual(s1, {"hits": 0, "misses": 2})
        calls = fake.calls
        v2, s2 = emb.cached_embeddings(db, e, "project", [("a", "python flask"), ("b", "logo design")])
        self.assertEqual(s2, {"hits": 2, "misses": 0})
        self.assertEqual(fake.calls, calls)                                    # nothing re-embedded
        np.testing.assert_allclose(v1, v2, atol=1e-2)                          # float16 storage
        _, s3 = emb.cached_embeddings(db, e, "project", [("a", "python flask CHANGED"), ("b", "logo design")])
        self.assertEqual(s3, {"hits": 1, "misses": 1})                         # text hash changed -> only that row
        self.assertEqual(db.embedding_cache.count_documents({}), 2)            # upsert, no duplicates
        row = db.embedding_cache.find_one({"entity_id": "a"})
        self.assertEqual(row["backend"], "sentence-transformers")
        lsa = fitted_lsa()
        _, s5 = emb.cached_embeddings(db, lsa, "project", [("a", "python flask")])
        self.assertEqual(s5["misses"], 1)                                      # other backend = separate key
        self.assertEqual(db.embedding_cache.count_documents({"entity_id": "a"}), 2)

    def test_ttl_cache(self):
        t = [0.0]
        c = emb.TTLCache(ttl=10, clock=lambda: t[0])
        c.set("k", 1)
        self.assertEqual(c.get("k"), 1)
        t[0] = 11
        self.assertIsNone(c.get("k"))
        self.assertEqual((c.hits, c.misses), (1, 1))


class MetricTests(unittest.TestCase):
    def test_ndcg_hand_computed(self):
        flags = np.array([[1, 0, 1], [0, 0, 0]], dtype=bool)
        got = ev.ndcg_at_k(flags, np.array([2, 2]), 3)
        dcg, idcg = 1 + 1 / np.log2(4), 1 + 1 / np.log2(3)
        self.assertAlmostEqual(got[0], dcg / idcg, places=6)
        self.assertEqual(got[1], 0.0)
        perfect = ev.ndcg_at_k(np.array([[1, 1, 0]], dtype=bool), np.array([2]), 3)
        self.assertAlmostEqual(perfect[0], 1.0, places=6)

    def test_coverage_and_jaccard_and_combine(self):
        top = np.array([[0, 1, 2], [1, 2, 3]])
        self.assertAlmostEqual(ev.coverage_at_k(top, 10, 3), 0.4)
        self.assertAlmostEqual(ev.coverage_at_k(top, 10, 1), 0.2)
        import scipy.sparse as sp
        q = sp.csr_matrix(np.array([[1, 1, 0], [0, 0, 0]], dtype=np.float32))
        c = sp.csr_matrix(np.array([[1, 0, 1], [0, 0, 0]], dtype=np.float32))
        j = ev.jaccard_matrix(q, c.T.tocsr(), np.array([2, 0], dtype=np.float32), np.array([2, 0], dtype=np.float32))
        self.assertAlmostEqual(float(j[0, 0]), 1 / 3, places=6)       # shared 1 / union 3
        self.assertEqual(float(j[1, 1]), 0.0)                          # both empty
        parts = {"a": np.array([[1.0]]), "b": np.array([[0.0]])}
        np.testing.assert_allclose(ev.combine_matrix(parts, {"a": 0.5, "b": 0.5}), [[0.5]])
        # component b unavailable for the row -> weights re-scaled over a alone
        np.testing.assert_allclose(ev.combine_matrix(parts, {"a": 0.5, "b": 0.5}, {"b": np.array([False])}), [[1.0]])

    def test_f1_from_base(self):
        from ml import evaluate_tfidf as base
        self.assertAlmostEqual(base.f1_score(0.5, 0.25), 2 * 0.5 * 0.25 / 0.75, places=6)


class ScoringTests(unittest.TestCase):
    def test_combine_rescales_and_skips_missing(self):
        s, used = hs.combine({"tfidf": 1.0, "semantic": 0.5, "skills": None, "experience": None, "budget": None}, hs.HYBRID_WEIGHTS)
        self.assertAlmostEqual(sum(used.values()), 1.0)
        self.assertEqual(set(used), {"tfidf", "semantic"})
        self.assertAlmostEqual(s, 0.4 * 1.0 + 0.6 * 0.5)               # .2/.5 and .3/.5
        self.assertEqual(hs.combine({"tfidf": None}, hs.HYBRID_WEIGHTS), (None, {}))
        self.assertAlmostEqual(sum(hs.HYBRID_WEIGHTS.values()), 1.0)

    def test_semantic_score_clips(self):
        self.assertEqual(hs.semantic_score(0.9, "lsa"), 1.0)
        self.assertAlmostEqual(hs.semantic_score(0.4, "lsa"), 0.5)
        self.assertEqual(hs.semantic_score(-0.2, "lsa"), 0.0)
        self.assertIsNone(hs.semantic_score(None, "lsa"))

    def test_budget_is_currency_aware(self):
        old = Config.USD_TO_INR, Config.DEFAULT_CURRENCY
        Config.USD_TO_INR, Config.DEFAULT_CURRENCY = 80.0, "INR"
        try:
            f = {"hourly_rate": 1000}                                   # INR / hour
            self.assertAlmostEqual(hs.budget_score(10, "HOURLY", "USD", f), 0.75)       # 10 USD = 800 INR, ratio 1.25
            self.assertEqual(hs.budget_score(10, "HOURLY", "USD", {"hourly_rate": 500}), 1.0)
            self.assertEqual(hs.budget_score(1000, "HOURLY", "INR", f), 1.0)
            self.assertAlmostEqual(hs.budget_score(10, "HOURLY", "INR", f), 0.0)       # 100x the budget
            self.assertIsNone(hs.budget_score(500, "FIXED", "USD", f))                  # fixed price not comparable
            self.assertIsNone(hs.budget_score(10, "HOURLY", "USD", {"hourly_rate": None}))
        finally:
            Config.USD_TO_INR, Config.DEFAULT_CURRENCY = old

    def test_explain_breakdown_sums(self):
        raw = {"tfidf": (0.5, 0.25), "semantic": (0.8, 0.64), "skills": (1.0, 1.0), "experience": (None, None), "budget": (None, None)}
        score, comps, boost = hs._assemble(raw, "hybrid", "lsa", 0.5, True)
        rec = {"score": score, "components": comps, "mode_used": "hybrid", "backend": "lsa", "matching_skills": ["Python"],
               "missing_skills": [], "personalisation": {"boost": boost}}
        ex = hs.explain(rec)
        self.assertAlmostEqual(boost, 0.05)
        self.assertAlmostEqual(ex["total_percent"], round(score * 100, 1), delta=0.1)
        self.assertAlmostEqual(sum(ex["weights"].values()), 1.0, places=3)
        self.assertFalse([c for c in ex["components"] if c["name"] == "experience"][0]["available"])
        self.assertTrue(ex["reasons"])
        self.assertEqual(ex["backend"], "lsa")


def make_tfidf_model(texts, ids):
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(texts).tocsr().astype(np.float32)
    return TfidfModel(vectorizer=vec, matrix=matrix, job_ids=ids)


class HybridBase(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        emb.reset_embedders()
        hs.clear_cache()
        self._saved = (hs._tfidf_model, hs._dataset_semantic)
        self.client_id = register("Cli", "cli@example.com", "CLIENT")
        self.fl_id = register("Fran", "fran@example.com", "FREELANCER")
        self.db.freelancers.update_one({"user_id": ObjectId(self.fl_id)}, {"$set": {
            "professional_title": "Python backend developer", "bio": "I build flask and django api services with postgres",
            "skills": ["Python", "Flask"], "experience_years": 4, "hourly_rate": 500}})
        now = datetime.now(timezone.utc)
        self.p_web = self._project("Flask API developer", "Need python flask backend api with rest and database", ["Python", "Flask"], 800, now)
        self.p_logo = self._project("Logo designer", "Need logo branding design with illustrator and photoshop", ["Illustrator"], 300, now)
        self.p_web2 = self._project("Django website", "Django python web developer for a website backend", ["Django", "Python"], 100, now)
        corp = corpus()
        self.lsa = fitted_lsa()
        emb.register_embedder(self.lsa)
        self.model = make_tfidf_model(corp, [f"j{i}" for i in range(len(corp))])
        hs._tfidf_model = lambda: self.model

    def tearDown(self):
        hs._tfidf_model, hs._dataset_semantic = self._saved
        emb.reset_embedders()
        hs.clear_cache()

    def _project(self, title, desc, skills, budget, now, status="OPEN", client=None):
        return self.db.projects.insert_one({
            "title": title, "description": desc, "required_skills": skills, "budget": budget, "budget_type": "HOURLY",
            "experience_level": "INTERMEDIATE", "status": status, "created_at": now,
            "client_id": ObjectId(client or self.client_id), "category": "Dev"}).inserted_id


class FreelancerRecommendationTests(HybridBase):
    def test_hybrid_ranks_relevant_first_with_backend_and_breakdown(self):
        res = hs.recommend_projects_for_freelancer(self.fl_id, k=10, mode="hybrid")
        self.assertEqual((res["mode_requested"], res["mode_used"], res["backend"]), ("hybrid", "hybrid", "lsa"))
        titles = [r["title"] for r in res["recommendations"]]
        self.assertEqual(titles[0], "Flask API developer")
        self.assertNotIn("Logo designer", titles)
        top = res["recommendations"][0]
        self.assertEqual(top["backend"], "lsa")
        self.assertAlmostEqual(sum(c["weight"] for c in top["components"].values()), 1.0, places=2)
        self.assertEqual(set(top["components"]), {"tfidf", "semantic", "skills", "experience", "budget"})
        ex = hs.explain(top)
        self.assertAlmostEqual(ex["total_percent"], top["match_percent"], delta=1.0)

    def test_modes_tfidf_and_semantic(self):
        t = hs.recommend_projects_for_freelancer(self.fl_id, mode="tfidf")
        self.assertEqual(t["mode_used"], "tfidf")
        self.assertIsNone(t["backend"])
        self.assertEqual(set(t["recommendations"][0]["components"]), {"tfidf"})
        s = hs.recommend_projects_for_freelancer(self.fl_id, mode="semantic")
        self.assertEqual((s["mode_used"], s["backend"]), ("semantic", "lsa"))
        self.assertEqual(set(s["recommendations"][0]["components"]), {"semantic"})
        self.assertEqual(hs.recommend_projects_for_freelancer(self.fl_id, mode="bogus")["mode_requested"], "hybrid")

    def test_fallback_when_artifacts_missing(self):
        emb.reset_embedders()
        hs._tfidf_model = lambda: None
        old = Config.EMBEDDING_BACKEND
        Config.EMBEDDING_BACKEND = "lsa"
        try:
            res = hs.recommend_projects_for_freelancer(self.fl_id, mode="hybrid", use_cache=False)
            self.assertEqual(res["mode_used"], "basic")
            self.assertTrue(res["warnings"])
            self.assertEqual(res["recommendations"][0]["title"], "Flask API developer")   # skills still work
            sem = hs.recommend_projects_for_freelancer(self.fl_id, mode="semantic", use_cache=False)
            self.assertEqual(sem["mode_used"], "basic")
            hs._tfidf_model = lambda: self.model
            nosem = hs.recommend_projects_for_freelancer(self.fl_id, mode="hybrid", use_cache=False)
            self.assertEqual(nosem["mode_used"], "hybrid_no_semantic")
            self.assertNotIn("semantic", nosem["recommendations"][0]["components"])
            self.assertIsNone(nosem["backend"] if nosem["mode_used"] == "basic" else None)
            self.assertEqual(hs.recommend_projects_for_freelancer(self.fl_id, mode="semantic", use_cache=False)["mode_used"], "tfidf")
        finally:
            Config.EMBEDDING_BACKEND = old

    def test_applied_projects_hidden(self):
        self.db.applications.insert_one({"project_id": self.p_web, "freelancer_id": ObjectId(self.fl_id), "status": "PENDING",
                                         "applied_at": datetime.now(timezone.utc)})
        titles = [r["title"] for r in hs.recommend_projects_for_freelancer(self.fl_id)["recommendations"]]
        self.assertNotIn("Flask API developer", titles)

    def test_personalisation_boost_from_saved_and_applied(self):
        base = {r["id"]: r for r in hs.recommend_projects_for_freelancer(self.fl_id, use_cache=False)["recommendations"]}
        self.assertEqual(base[str(self.p_web2)]["personalisation"]["boost"], 0.0)
        self.db.saved_projects.insert_one({"user_id": ObjectId(self.fl_id), "project_id": self.p_web, "created_at": datetime.now(timezone.utc)})
        after = hs.recommend_projects_for_freelancer(self.fl_id, use_cache=False)
        self.assertTrue(after["personalisation_used"])
        boosted = {r["id"]: r for r in after["recommendations"]}[str(self.p_web2)]
        self.assertGreater(boosted["personalisation"]["boost"], 0.0)
        self.assertLessEqual(boosted["personalisation"]["boost"], hs.PERSONAL_BOOST_MAX)
        self.assertGreater(boosted["score"], base[str(self.p_web2)]["score"])
        self.assertTrue(any("saved or applied" in r for r in boosted["reasons"]))
        # modes other than hybrid are never personalised
        sem = hs.recommend_projects_for_freelancer(self.fl_id, mode="semantic", use_cache=False)
        self.assertEqual(sem["recommendations"][0]["personalisation"]["boost"], 0.0)

    def test_result_cache(self):
        a = hs.recommend_projects_for_freelancer(self.fl_id)
        b = hs.recommend_projects_for_freelancer(self.fl_id)
        self.assertFalse(a["cached"])
        self.assertTrue(b["cached"])
        self.db.freelancers.update_one({"user_id": ObjectId(self.fl_id)}, {"$set": {"skills": ["Python", "Flask", "Django"]}})
        self.assertFalse(hs.recommend_projects_for_freelancer(self.fl_id)["cached"])    # profile changed -> new key

    def test_platform_embeddings_cached_in_db(self):
        hs.recommend_projects_for_freelancer(self.fl_id, use_cache=False)
        n = self.db.embedding_cache.count_documents({"entity_type": "project", "backend": "lsa"})
        self.assertEqual(n, 3)
        res = hs.recommend_projects_for_freelancer(self.fl_id, use_cache=False)
        self.assertEqual(res["cache"]["misses"], 0)


class ColdStartTests(HybridBase):
    def test_empty_profile_gets_labelled_cold_start(self):
        new_id = register("Newbie", "new@example.com", "FREELANCER")
        self.db.applications.insert_one({"project_id": self.p_logo, "freelancer_id": ObjectId(self.fl_id), "status": "PENDING",
                                         "applied_at": datetime.now(timezone.utc)})
        res = hs.recommend_projects_for_freelancer(new_id, k=5)
        self.assertTrue(res["cold_start"])
        self.assertFalse(res["profile_ready"])
        self.assertEqual(res["mode_used"], "cold_start")
        self.assertTrue(all(r["cold_start"] for r in res["recommendations"]))
        self.assertEqual(res["recommendations"][0]["title"], "Logo designer")        # most applied-to first
        self.assertIn("Popular", res["recommendations"][0]["reasons"][0])
        self.assertTrue(res["warnings"])
        self.assertTrue(hs.explain(res["recommendations"][0])["cold_start"])
        direct = hs.recommend_for_cold_start(new_id, k=2)
        self.assertEqual(len(direct["recommendations"]), 2)

    def test_unknown_user(self):
        res = hs.recommend_projects_for_freelancer(str(ObjectId()))
        self.assertTrue(res["cold_start"])


class ClientRecommendationTests(HybridBase):
    def test_freelancers_for_project(self):
        other = register("Dora", "dora@example.com", "FREELANCER")
        self.db.freelancers.update_one({"user_id": ObjectId(other)}, {"$set": {
            "professional_title": "Logo designer", "bio": "branding logo illustrator photoshop", "skills": ["Illustrator"]}})
        res = hs.recommend_freelancers_for_project(self.p_web, k=5)
        self.assertEqual(res["mode_used"], "hybrid")
        names = [r["title"] for r in res["recommendations"]]
        self.assertEqual(names[0], "Fran")
        self.assertNotIn("Dora", names)
        self.assertEqual(res["recommendations"][0]["kind"], "freelancer")
        self.assertEqual(res["recommendations"][0]["backend"], "lsa")
        self.assertEqual(hs.recommend_freelancers_for_project(str(ObjectId()))["recommendations"], [])


class JobRecommendationTests(HybridBase):
    def test_jobs_via_chunked_store(self):
        docs = [("Flask API engineer", "python flask backend api rest database", ["Python", "Flask"]),
                ("Logo artist", "logo design branding illustrator photoshop", ["Illustrator"]),
                ("Django developer", "django python api backend server", ["Django", "Python"])]
        ids, texts = [], []
        for title, text, skills in docs:
            _id = self.db.api_jobs.insert_one({"title": title, "description": text, "location": "US", "is_hourly": True,
                                               "hourly_low": 20, "hourly_high": 40}).inserted_id
            self.db.ml_processed_jobs.insert_one({"source_id": _id, "processed_text": text, "listed_skills": skills,
                                                  "category": "Dev", "cleaned_description": text})
            ids.append(str(_id))
            texts.append(text)
        d = tempfile.mkdtemp()
        try:
            matrix = self.lsa.embed(texts).astype(np.float16)
            emb.EmbeddingStore.save(matrix, ids, {"id_kind": "source_id"}, "lsa", d)
            store = emb.EmbeddingStore.load("lsa", d)
            hs._dataset_semantic = lambda: (self.lsa, store)
            hs._tfidf_model = lambda: None                                # semantic only path
            res = hs.recommend_projects_for_freelancer(self.fl_id, k=5, mode="hybrid", source="jobs", use_cache=False)
            self.assertEqual(res["mode_used"], "hybrid_no_tfidf")
            self.assertEqual(res["recommendations"][0]["title"], "Flask API engineer")
            self.assertNotIn("Logo artist", [r["title"] for r in res["recommendations"]])
            top = res["recommendations"][0]
            self.assertEqual(top["currency"], "USD")
            self.assertIn("semantic", top["components"])
            self.assertIn("budget", top["components"])                      # hourly USD range vs INR rate, converted
            # no embeddings, no model: honest empty result, no exception
            hs._dataset_semantic = lambda: (None, None)
            res2 = hs.recommend_projects_for_freelancer(self.fl_id, mode="hybrid", source="jobs", use_cache=False)
            self.assertEqual((res2["mode_used"], res2["recommendations"]), ("basic", []))
            self.assertTrue(res2["warnings"])
            store.matrix._mmap.close() if hasattr(store.matrix, "_mmap") else None
        finally:
            shutil.rmtree(d, ignore_errors=True)


class BuildEmbeddingsTests(unittest.TestCase):
    def test_build_resume_and_up_to_date(self):
        import ml.build_embeddings as be
        d = tempfile.mkdtemp()
        try:
            texts = corpus(60)
            ids = [f"id{i}" for i in range(60)]
            meta = be.build("lsa", ids, texts, "source_id", "test", d, "float16", 8, progress_print=False)
            self.assertEqual((meta["rows"], meta["backend"], meta["dtype"]), (60, "lsa", "float16"))
            store = emb.EmbeddingStore.load("lsa", d)
            self.assertEqual(store.matrix.shape[0], 60)
            again = be.build("lsa", ids, texts, "source_id", "test", d, "float16", 8, progress_print=False)
            self.assertEqual(again["created_at"], meta["created_at"])         # fingerprint match: not rebuilt
            changed = be.build("lsa", ids, texts[:-1] + ["something else"], "source_id", "test", d, "float16", 8, progress_print=False)
            self.assertNotEqual(changed["fingerprint"], meta["fingerprint"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_resume_continues_from_progress(self):
        import ml.build_embeddings as be
        d = tempfile.mkdtemp()
        try:
            texts, ids = corpus(40), [f"i{i}" for i in range(40)]
            paths = emb.EmbeddingStore.paths("lsa", d)
            lsa = emb.LSAEmbedder(n_components=8)
            lsa.fit(texts)
            fp = be.fingerprint(ids, texts)
            lsa.meta["corpus_fingerprint"] = fp
            lsa.save(d)
            full = lsa.embed(texts)
            partial = os.path.join(d, "emb_lsa.partial.npy")
            arr = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(40, lsa.dim))
            arr[:20] = full[:20].astype(np.float16)
            arr[20:] = 99                                                      # garbage: must be overwritten on resume
            arr.flush()
            del arr
            paths["progress"].write_text(json.dumps({"fingerprint": fp, "backend": "lsa", "dtype": "float16", "rows": 40, "done": 20}))
            be.build("lsa", ids, texts, "source_id", "test", d, "float16", 8, batch_size=10, resume=True, progress_print=False)
            out = np.load(paths["npy"])
            np.testing.assert_allclose(out.astype(np.float32), full, atol=2e-3)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class ReportAndNotifyTests(HybridBase):
    def test_save_and_latest_report(self):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "r.json")
            self.assertIsNone(hs.latest_semantic_report(path=path))
            self.assertIsNone(hs.save_semantic_report(path=path))
            with open(path, "w") as fh:
                json.dump({"kind": "semantic", "backends_run": ["lsa"], "x": 1}, fh)
            self.assertEqual(hs.latest_semantic_report(path=path)["x"], 1)       # file fallback
            rid = hs.save_semantic_report(path=path)
            self.assertTrue(rid)
            row = self.db.evaluation_reports.find_one({"kind": "semantic"})
            self.assertEqual(row["backends_run"], ["lsa"])
            self.assertNotIn("generated_at", row)
            self.assertEqual(hs.latest_semantic_report(path=path)["x"], 1)
        finally:
            shutil.rmtree(d)

    def test_notify_once_per_day(self):
        first = hs.notify_new_recommendations(self.fl_id)
        self.assertTrue(first)
        self.assertIsNone(hs.notify_new_recommendations(self.fl_id))
        n = self.db.notifications.find_one({"user_id": ObjectId(self.fl_id)})
        self.assertEqual(n["type"], "recommendation")
        self.db.notifications.update_one({"_id": n["_id"]}, {"$set": {"created_at": datetime.now(timezone.utc) - timedelta(hours=25)}})
        self.assertTrue(hs.notify_new_recommendations(self.fl_id))

    def test_no_notification_for_cold_start(self):
        new_id = register("Newbie", "new@example.com", "FREELANCER")
        self.assertIsNone(hs.notify_new_recommendations(new_id))


class RouteTests(HybridBase):
    def test_freelancer_page_and_json(self):
        c, uid = logged_in_client("Gina", "gina@example.com", "FREELANCER", csrf=False)
        self.db.freelancers.update_one({"user_id": ObjectId(uid)}, {"$set": {"skills": ["Python", "Flask"], "bio": "python flask backend api"}})
        r = c.get("/ai-recommendations/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("Flask API developer", html)
        self.assertIn("How was this score calculated?", html)
        self.assertEqual(c.get("/ai-recommendations/?source=jobs&mode=semantic").status_code, 200)
        j = c.get("/ai-recommendations/api/freelancer?mode=tfidf&k=3")
        self.assertEqual(j.status_code, 200)
        body = j.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["mode_used"], "tfidf")
        self.assertIn("explanation", body["recommendations"][0])
        self.assertEqual(c.get("/ai-recommendations/api/freelancer?mode=garbage&k=abc").status_code, 200)

    def test_cold_start_page(self):
        c, _ = logged_in_client("Zed", "zed@example.com", "FREELANCER", csrf=False)
        html = c.get("/ai-recommendations/").get_data(as_text=True)
        self.assertIn("Your profile is empty", html)

    def test_client_authorisation(self):
        c, uid = logged_in_client("Owner", "owner@example.com", "CLIENT", csrf=False)
        mine = self._project("Mine", "python flask api backend", ["Python"], 100, datetime.now(timezone.utc), client=uid)
        self.assertEqual(c.get("/ai-recommendations/").status_code, 200)               # project picker
        self.assertEqual(c.get(f"/ai-recommendations/project/{mine}").status_code, 200)
        self.assertEqual(c.get(f"/ai-recommendations/project/{self.p_web}").status_code, 403)   # someone else's
        self.assertEqual(c.get(f"/ai-recommendations/api/project/{self.p_web}").status_code, 403)
        self.assertEqual(c.get(f"/ai-recommendations/project/{ObjectId()}").status_code, 404)
        self.assertEqual(c.get("/ai-recommendations/project/not-an-id").status_code, 404)
        self.assertEqual(c.get("/ai-recommendations/api/freelancer").status_code, 403)   # wrong role
        j = c.get(f"/ai-recommendations/api/project/{mine}")
        self.assertEqual(j.status_code, 200)
        admin = create_admin()
        a = make_client(False)
        a.post("/login", data={"email": "admin@example.com", "password": "Passw0rd!x"})
        self.assertEqual(a.get(f"/ai-recommendations/project/{mine}").status_code, 200)

    def test_anonymous_and_freelancer_blocked_from_project_page(self):
        anon = make_client(False)
        self.assertIn(anon.get("/ai-recommendations/").status_code, (302, 401, 403))
        f, _ = logged_in_client("Fx", "fx@example.com", "FREELANCER", csrf=False)
        self.assertEqual(f.get(f"/ai-recommendations/project/{self.p_web}").status_code, 403)

    def test_save_toggle_requires_csrf(self):
        c, uid = logged_in_client("Sam", "sam@example.com", "FREELANCER", csrf=True)
        bad = c.post("/ai-recommendations/api/save", json={"kind": "project", "id": str(self.p_web)})
        self.assertIn(bad.status_code, (400, 403))
        self.assertEqual(self.db.saved_projects.count_documents({}), 0)
        ok = post_json(c, "/ai-recommendations/api/save", {"kind": "project", "id": str(self.p_web)})
        self.assertTrue(ok.get_json()["saved"])
        self.assertEqual(self.db.saved_projects.count_documents({"user_id": ObjectId(uid)}), 1)
        off = post_json(c, "/ai-recommendations/api/save", {"kind": "project", "id": str(self.p_web)})
        self.assertFalse(off.get_json()["saved"])
        self.assertEqual(post_json(c, "/ai-recommendations/api/save", {"kind": "project", "id": "bad"}).status_code, 400)
        self.assertEqual(post_json(c, "/ai-recommendations/api/save", {"kind": "project", "id": str(ObjectId())}).status_code, 404)

    def test_rate_limit(self):
        c, _ = logged_in_client("Rl", "rl@example.com", "FREELANCER", csrf=False)
        codes = [c.get("/ai-recommendations/api/freelancer").status_code for _ in range(32)]
        self.assertEqual(codes[0], 200)
        self.assertEqual(codes[-1], 429)


if __name__ == "__main__":
    unittest.main()
