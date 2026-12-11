"""
Tests for ml/evaluate_tfidf.py (Phase 13 offline TF-IDF evaluation). No MongoDB needed.

    python -m unittest test_phase13_offline -v

Hand-calculated expectations for the metrics, leakage checks for the data split, and a check that the saved
report in reports/ is exactly what the code renders from its own JSON (so no number in it was typed by hand).
"""

import json
import os
import unittest

import numpy as np

from ml import evaluate_tfidf as ev
from ml.tfidf_vectorizer import DEFAULT_CONFIG, fit_tfidf

ROOT = os.path.dirname(os.path.abspath(__file__))


def rec(key, text, category="web", skills=("python", "flask")):
    return {"_key": key, "processed_text": text, "category": category, "listed_skills": list(skills)}


class TestMetricsByHand(unittest.TestCase):
    def test_random_mrr(self):
        # 4 candidates, 1 relevant: positions 1..4 equally likely -> (1 + 1/2 + 1/3 + 1/4) / 4
        self.assertAlmostEqual(ev.random_mrr(4, 1), (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
        self.assertAlmostEqual(ev.random_mrr(5, 5), 1.0)           # everything relevant -> first is relevant
        self.assertIsNone(ev.random_mrr(5, 0))

    def test_precision_recall_f1_mrr(self):
        flags = np.array([[True, False, False], [False, True, False], [False, False, False]])
        n_rel = np.array([2, 1, 0])                                # third query has nothing relevant -> excluded
        m = ev.metrics_for_label(flags, n_rel, n_catalog=10, ks=(1, 3))
        self.assertEqual(m["n_queries"], 2)
        pq = m["per_query"]
        self.assertEqual(list(pq["precision@1"]), [1.0, 0.0])
        self.assertEqual(list(pq["recall@1"]), [0.5, 0.0])
        self.assertAlmostEqual(pq["precision@3"][0], 1 / 3)
        self.assertEqual(list(pq["recall@3"]), [0.5, 1.0])
        self.assertAlmostEqual(pq["f1@3"][1], 2 * (1 / 3) * 1 / (1 / 3 + 1))
        self.assertEqual(list(pq["rr"]), [1.0, 0.5])
        self.assertEqual(list(pq["random_precision@1"]), [0.2, 0.1])      # r / n
        s = ev.summarise(pq, (1, 3))
        self.assertAlmostEqual(s["mrr"], 0.75)
        self.assertAlmostEqual(s["at_k"]["1"]["hit_rate"], 0.5)

    def test_a_query_with_no_hit_in_the_list_has_reciprocal_rank_zero(self):
        m = ev.metrics_for_label(np.array([[False, False]]), np.array([3]), 20, (1,))
        self.assertEqual(list(m["per_query"]["rr"]), [0.0])

    def test_bootstrap_interval_contains_the_mean_and_is_reproducible(self):
        values = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1], dtype=float)
        low, high = ev.bootstrap_ci(values)
        self.assertLessEqual(low, values.mean())
        self.assertGreaterEqual(high, values.mean())
        self.assertEqual([low, high], ev.bootstrap_ci(values))


class TestRetrievalOnATinyCorpus(unittest.TestCase):
    def test_ranking_and_relevance_flags(self):
        train = [rec(0, "python flask web api backend", "web", ("python", "flask", "api")),
                 rec(1, "logo design branding illustrator", "design", ("logo", "illustrator")),
                 rec(2, "python django web backend server", "web", ("python", "django"))]
        query = [rec(9, "flask api python backend", "web", ("python", "flask"))]
        vectorizer, matrix = fit_tfidf([r["processed_text"] for r in train], DEFAULT_CONFIG.__class__(min_df=1, max_df=1.0, ngram_range=(1, 1)))
        train_labels = ev.Labels(train)
        q_labels = ev.Labels(query, train_labels.skill_index, train_labels.category_index)
        q_matrix = vectorizer.transform([query[0]["processed_text"]]).tocsr().astype(np.float32)
        idx, cos, flags, n_rel = ev.retrieve(q_matrix, matrix, q_labels, train_labels, top_n=3)
        self.assertEqual(list(idx[0]), [0, 2, 1])                          # most similar wording first
        self.assertTrue(cos[0][0] > cos[0][1] > cos[0][2] >= 0)
        # skills label: >= 2 shared skills -> only train doc 0 (python+flask); category label: docs 0 and 2
        self.assertEqual(list(flags["skills"][0]), [True, False, False])
        self.assertEqual(list(flags["category"][0]), [True, True, False])
        self.assertEqual((n_rel["skills"][0], n_rel["category"][0]), (1, 2))

    def test_labels_are_case_and_space_insensitive_and_unknown_skills_are_ignored(self):
        train_labels = ev.Labels([rec(0, "a", "Web  Dev", ("Python", "FLASK"))])
        query = ev.Labels([rec(1, "b", "web dev", (" python ", "flask", "unseen skill"))], train_labels.skill_index,
                          train_labels.category_index)
        self.assertEqual(int((query.skills @ train_labels.skills.T).toarray()[0, 0]), 2)
        self.assertEqual(query.categories[0], train_labels.categories[0])


class TestNoLeakage(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_roughly_70_15_15(self):
        records = [rec(i, f"text {i}") for i in range(6000)]
        parts = ev.prepare(records)
        keys = {name: {r["_key"] for r in items} for name, items in parts.items()}
        self.assertEqual(keys["train"] & keys["validation"], set())
        self.assertEqual(keys["train"] & keys["evaluation"], set())
        self.assertEqual(keys["validation"] & keys["evaluation"], set())
        self.assertEqual(sum(len(v) for v in keys.values()), 6000)
        for name, share in (("train", 0.70), ("validation", 0.15), ("evaluation", 0.15)):
            self.assertAlmostEqual(len(keys[name]) / 6000, share, delta=0.03)
        self.assertEqual({k: [r["_key"] for r in v] for k, v in ev.prepare(records).items()},
                         {k: [r["_key"] for r in v] for k, v in parts.items()})
        self.assertNotEqual(ev.assign_split(7, seed=1), None)

    def test_postings_without_a_label_are_not_used(self):
        parts = ev.prepare([rec(1, "x", category=None), rec(2, "y", skills=()), rec(3, "z")])
        self.assertEqual(sum(len(v) for v in parts.values()), 1)

    def test_the_vectorizer_is_fitted_on_train_text_only(self):
        """A word that exists only in a query text must not be in the vocabulary fitted on the train text."""
        train_texts = ["python flask api backend", "python django web backend", "logo design branding"]
        vectorizer, _ = fit_tfidf(train_texts, DEFAULT_CONFIG.__class__(min_df=1, max_df=1.0, ngram_range=(1, 1)))
        self.assertNotIn("zzzquery", vectorizer.vocabulary_)
        query_vector = vectorizer.transform(["zzzquery python"])
        self.assertEqual(query_vector.nnz, 1)                              # only 'python' is known

    def test_the_text_the_model_sees_does_not_contain_the_label_trailer(self):
        from ml.preprocessing import preprocess_job
        doc = {"_id": 1, "title": "Flask developer", "description":
               "We need a Flask developer to build an API for our shop and maintain it.Posted On: February 17, 2024 09:09 UTC"
               "Category: Web DevelopmentSkills:Python, FlaskCountry: Indiaclick to apply"}
        result = preprocess_job(doc)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.record["category"].lower(), "web development")
        self.assertNotIn("posted", result.record["processed_text"])
        self.assertNotIn("category", result.record["processed_text"])
        self.assertNotIn("skills", result.record["processed_text"].split())


class TestSavedReport(unittest.TestCase):
    PATH_JSON = os.path.join(ROOT, "reports", "tfidf_offline_evaluation.json")
    PATH_MD = os.path.join(ROOT, "reports", "tfidf_offline_evaluation.md")

    def setUp(self):
        if not os.path.exists(self.PATH_JSON):
            self.skipTest("run `python ml/evaluate_tfidf.py` to create the report first")

    def test_markdown_is_exactly_what_the_code_renders_from_the_json(self):
        with open(self.PATH_JSON, encoding="utf-8") as handle:
            report = json.load(handle)
        with open(self.PATH_MD, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), ev.render_markdown(report))

    def test_report_numbers_are_internally_consistent(self):
        with open(self.PATH_JSON, encoding="utf-8") as handle:
            report = json.load(handle)
        split = report["split"]
        self.assertEqual(report["catalogue_size"], split["train"])
        self.assertEqual(report["source"]["csv_rows"], 53058)                  # the original dataset size
        self.assertEqual(report["source"]["csv_rows"] - report["source"]["empty_or_too_short"]
                         - report["source"]["duplicates_removed"], report["source"]["usable_records"])
        for label in ev.LABELS:
            result = report["evaluation_results"]["labels"][label]
            for k, row in result["at_k"].items():
                for name in ("precision", "recall", "f1", "hit_rate"):
                    self.assertTrue(0 <= row[name] <= 1, (label, k, name))
                self.assertLessEqual(row["precision"], row["hit_rate"] + 1e-9)    # a hit is needed for any precision
            ks = sorted(int(k) for k in result["at_k"])
            hits = [result["at_k"][str(k)]["hit_rate"] for k in ks]
            self.assertEqual(hits, sorted(hits))                                   # hit rate cannot fall as K grows
            self.assertTrue(0 <= result["mrr"] <= 1)


if __name__ == "__main__":
    unittest.main()
