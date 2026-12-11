# FreelanceMatch - semantic vs TF-IDF vs hybrid evaluation (PROXY, offline)

Generated: 2026-12-07T03:47:14+00:00 - run time 36.2 s

> **PROXY EVALUATION.** The relevance labels are derived from dataset metadata (Category / listed Skills written by job
> posters). They are not human relevance judgements and are not model inputs. The numbers say how well each method
> finds postings from the same field. They are not an accuracy of recommendations and say nothing about hiring outcomes.

## Which backends actually ran

- **lsa**: RAN (model `tfidf-svd-128`, 128 dimensions, fit+embed 7.8 s).
- **sentence-transformers**: NOT RUN in this report - The 'sentence-transformers' package is not installed (pip install -r requirements-ml.txt).. No numbers are reported for it.

Backends run: **lsa**. To produce the sentence-transformers numbers on a machine that can download the model (`pip install -r requirements-ml.txt`):

    python ml/evaluate_semantic.py --backend sentence-transformers

The LSA numbers below must NOT be read as sentence-transformers numbers: LSA is a weaker, corpus-specific model (TF-IDF + truncated SVD), not a pretrained transformer.

## Protocol

Same as `reports/tfidf_offline_evaluation.md` (shared code in `ml/evaluate_tfidf.py`): `dataset/upwork-jobs.csv` (SHA-256 `e8b3a7cb1c763d7b...`), 53058 rows -> 50473 usable after Phase 7 preprocessing and de-duplication. Seeded hash split: train 34966, validation 7606, evaluation 7402. Candidates = the 34966 train postings. Queries: 1000 evaluation postings (validation grid: 400). TF-IDF vocabulary and LSA model are fitted on train only.

- Labels: **skills** - candidate shares >= 2 listed skills with the query posting (PROXY label); **category** - candidate has the same Category as the query posting (PROXY label).
- Hybrid = weighted TF-IDF + semantic + skill overlap; default weights {'tfidf': 0.2, 'semantic': 0.3, 'skills': 0.3}. skills overlap uses skills found in the TEXT by the Phase 7 dictionary, never the listed-skills label; experience and budget are not defined for posting-vs-posting queries and are left out (weights re-scaled).
- LSA dimensions: 128. Metrics within the top 100 ranked candidates.

## Validation: hybrid weight sensitivity (not the headline)

Backend `lsa` - best on validation (MRR, skills label): **tfidf_heavy**

| System | MRR skills | P@5 skills | MRR category | P@5 category |
|---|---|---|---|---|
| tfidf | 0.588 | 0.412 | 0.531 | 0.359 |
| semantic | 0.510 | 0.387 | 0.508 | 0.353 |
| hybrid:default | 0.577 | 0.440 | 0.551 | 0.385 |
| hybrid:text_only | 0.561 | 0.431 | 0.551 | 0.381 |
| hybrid:semantic_heavy | 0.564 | 0.413 | 0.533 | 0.381 |
| hybrid:tfidf_heavy | 0.623 | 0.457 | 0.556 | 0.398 |

## Final results (evaluation part)

### Label `skills` - candidate shares >= 2 listed skills with the query posting (PROXY label)

| System | P@1 | P@3 | P@5 | P@10 | R@10 | F1@10 | MRR (95% CI) | NDCG@5 | NDCG@10 | Coverage@10 | ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tfidf (baseline) | 0.492 | 0.467 | 0.458 | 0.435 | 0.0215 | 0.030 | 0.625 (0.600-0.650) | 0.466 | 0.448 | 0.221 | 0.85 |
| semantic [lsa] | 0.457 | 0.442 | 0.432 | 0.419 | 0.0157 | 0.022 | 0.583 (0.556-0.609) | 0.438 | 0.428 | 0.225 | 0.27 |
| hybrid [lsa] | 0.540 | 0.483 | 0.477 | 0.450 | 0.0200 | 0.028 | 0.644 (0.617-0.670) | 0.488 | 0.467 | 0.223 | 1.29 |
| hybrid_tuned [lsa] | 0.535 | 0.490 | 0.480 | 0.459 | 0.0218 | 0.030 | 0.650 (0.626-0.675) | 0.492 | 0.474 | 0.224 | 1.29 |

Queries: 906; average relevant candidates per query 846. Random-ranking expectations: P@5 0.024, P@10 0.024, MRR 0.08165.

### Label `category` - candidate has the same Category as the query posting (PROXY label)

| System | P@1 | P@3 | P@5 | P@10 | R@10 | F1@10 | MRR (95% CI) | NDCG@5 | NDCG@10 | Coverage@10 | ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tfidf (baseline) | 0.434 | 0.434 | 0.422 | 0.405 | 0.0138 | 0.024 | 0.577 (0.553-0.601) | 0.427 | 0.413 | 0.221 | 0.85 |
| semantic [lsa] | 0.429 | 0.414 | 0.413 | 0.392 | 0.0102 | 0.019 | 0.555 (0.531-0.582) | 0.416 | 0.401 | 0.225 | 0.27 |
| hybrid [lsa] | 0.460 | 0.434 | 0.430 | 0.408 | 0.0118 | 0.021 | 0.577 (0.552-0.602) | 0.436 | 0.419 | 0.223 | 1.29 |
| hybrid_tuned [lsa] | 0.469 | 0.442 | 0.435 | 0.415 | 0.0130 | 0.023 | 0.588 (0.562-0.612) | 0.442 | 0.426 | 0.224 | 1.29 |

Queries: 1000; average relevant candidates per query 869. Random-ranking expectations: P@5 0.025, P@10 0.025, MRR 0.08539.

## Reading the results (generated from the numbers above)

- `semantic [lsa]` underperforms TF-IDF on label `skills`: MRR -0.042, Precision@5 -0.026, NDCG@10 -0.020. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.
- `semantic [lsa]` underperforms TF-IDF on label `category`: MRR -0.022, Precision@5 -0.009, NDCG@10 -0.013. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.
- `hybrid [lsa]` outperforms TF-IDF on label `skills`: MRR +0.019, Precision@5 +0.019, NDCG@10 +0.019. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.
- `hybrid [lsa]` outperforms TF-IDF on label `category`: MRR +0.000, Precision@5 +0.008, NDCG@10 +0.005. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.
- `hybrid_tuned [lsa]` outperforms TF-IDF on label `skills`: MRR +0.025, Precision@5 +0.022, NDCG@10 +0.026. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.
- `hybrid_tuned [lsa]` outperforms TF-IDF on label `category`: MRR +0.011, Precision@5 +0.012, NDCG@10 +0.013. The MRR 95% intervals overlap, so this difference is NOT clearly beyond sampling noise.

ms/query is wall-clock for query encoding plus scoring ALL train postings on this machine (2 CPU cores, no GPU); it is a rough relative figure, not a benchmark.

## Limitations

- Proxy labels (see top): a posting can be a good match without sharing 2 listed skills, and the text may mention the labels' words.
- Only LSA was run here. The pretrained sentence-transformers model could not be downloaded in this environment, so there is NO number for it.
- The hybrid here omits experience and budget (undefined for posting-vs-posting queries) and uses text-derived skills; the live product also uses those signals plus personalisation, which this protocol cannot measure.
- Hybrid weights are design choices (defaults) plus a small validation grid; they were not learned from hiring outcomes.
- Coverage@10 counts catalogue items that appear in any query's top 10, so it grows with the number of queries.
- One scrape of Upwork postings; results may not carry over to other data. Real recommendation quality needs real applications/feedback (admin page "Model evaluation").
