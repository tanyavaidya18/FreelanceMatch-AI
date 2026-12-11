# Model evaluation (the three stored reports, unedited)

Semantic and TF-IDF recommendation numbers come from offline/proxy evaluation, not real user outcomes. Sentence-Transformers was NOT evaluated in the sandbox. On a laptop:
`pip install -r requirements-ml.txt && python ml/build_embeddings.py --backend sentence-transformers && python ml/evaluate_semantic.py`

---

# FreelanceMatch - TF-IDF text-similarity evaluation (offline, from the original CSV)

Generated: 2026-11-29T05:58:42+00:00 - run time 27.6 s

> This evaluates ONLY the TF-IDF / cosine-similarity retrieval of related job postings against proxy labels.
> It does not evaluate the Phase 9/10 engines, is not an accuracy of recommendations, and says nothing about
> real hiring outcomes. See "Limitations".

## Data preparation

1. Read `dataset/upwork-jobs.csv` (SHA-256 `e8b3a7cb1c763d7b...`, read-only): 53058 rows.
2. Ran the real Phase 7 preprocessing: 23 rows empty / too short, 2562 exact duplicates removed -> 50473 usable postings.
3. Kept postings that state a Category and at least one Skill (the labels). Split by a seeded hash (seed 13): **train 34966**, **validation 7606**, **evaluation 7402**.
4. TF-IDF fitted on the TRAIN part only; train postings are the candidates. Queries come from the validation or evaluation part, so no query is its own answer and no evaluation text influenced the vocabulary or IDF weights.
5. The text TF-IDF sees is title + description WITHOUT the Category/Skills trailer, so the labels are not model inputs.
6. Relevance labels: **skills** - candidate shares >= 2 listed skills with the query posting; **category** - candidate has the same Category as the query posting.
7. Two TF-IDF settings were compared on the validation part; the evaluation part was used once, for the chosen setting.

## Validation: choosing the TF-IDF setting

| Setting | Queries | MRR (skills) | Precision@5 (skills) | MRR (category) | Precision@5 (category) |
|---|---|---|---|---|---|
| unigrams only (1,1) | 899 | 0.636 | 0.467 | 0.614 | 0.437 |
| words + word pairs (1,2)  [shipped default] | 899 | 0.629 | 0.457 | 0.612 | 0.435 |

Chosen: **unigrams only (1,1)** (highest validation MRR (skills label); ties keep the shipped default).

## Final results - evaluation part (candidates: 34966 train postings, vocabulary 21975 terms)

### Label `skills` - candidate shares >= 2 listed skills with the query posting

Queries: **1817** - average relevant candidates per query: 894

| K | Precision@K | (random) | Recall@K | (random) | F1@K | (random) | Hit rate |
|---|---|---|---|---|---|---|---|
| 1 | 0.511 | 0.026 | 0.0036 | 0.0000 | 0.006 | 0.000 | 0.511 |
| 3 | 0.489 | 0.026 | 0.0081 | 0.0001 | 0.013 | 0.000 | 0.724 |
| 5 | 0.481 | 0.026 | 0.0127 | 0.0001 | 0.019 | 0.000 | 0.795 |
| 10 | 0.464 | 0.026 | 0.0216 | 0.0003 | 0.031 | 0.001 | 0.865 |

MRR (within the top 100): **0.638** (95 % CI 0.618 - 0.655; random ranking: 0.08545)
Precision@5: 95 % CI 0.465 - 0.496

### Label `category` - candidate has the same Category as the query posting

Queries: **2000** - average relevant candidates per query: 854

| K | Precision@K | (random) | Recall@K | (random) | F1@K | (random) | Hit rate |
|---|---|---|---|---|---|---|---|
| 1 | 0.474 | 0.024 | 0.0017 | 0.0000 | 0.003 | 0.000 | 0.474 |
| 3 | 0.439 | 0.024 | 0.0041 | 0.0001 | 0.008 | 0.000 | 0.673 |
| 5 | 0.427 | 0.024 | 0.0067 | 0.0001 | 0.013 | 0.000 | 0.749 |
| 10 | 0.407 | 0.024 | 0.0125 | 0.0003 | 0.022 | 0.001 | 0.827 |

MRR (within the top 100): **0.597** (95 % CI 0.579 - 0.614; random ranking: 0.08443)
Precision@5: 95 % CI 0.411 - 0.441

### Similarity score distribution (descriptive - NOT accuracy)

- Top-1 cosine: mean 0.397, median 0.343; mean cosine over the top 10: 0.293
- Histogram of the top-1 cosine (10 bins from 0 to 1): [0, 59, 626, 641, 323, 122, 54, 37, 30, 108]
- Mean cosine of relevant (skills) vs non-relevant postings inside the top 10: 0.328 vs 0.267
- Catalogue coverage@10 (share of candidates that appear in at least one top-10 list): 0.339
- Queries whose best match has cosine < 0.05 (nothing really similar): 0

## Limitations

- The labels are proxies written by job posters, not human relevance judgements; a posting can be a good match without sharing 2 listed skills.
- Recall@K is tiny by construction when thousands of candidates are relevant; read Precision@K, hit rate and MRR first.
- The description may mention the same technologies as the label, so label and text are related by nature (that topical match is what is measured).
- Only postings that state a category and skills are evaluated; others may behave differently.
- The dataset is one scrape of Upwork postings; results may not carry over to other data.
- This does not measure the Phase 9/10 recommenders, which add skills, experience, budget and category to the text score. Those can only be judged against real applications / feedback (admin page "Model evaluation").
- Cosine similarity is a similarity, not a probability or accuracy.

---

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

---

# Budget prediction - model evaluation (Phase 23A)

Generated 2026-12-07 09:04 UTC from `upwork-jobs.csv` (53058 rows). All numbers below were computed by `ml/train_budget_model.py` on a held-out 20 % test split (seed 42). Amounts are **USD** (fixed price) and **USD per hour** (hourly); the two are never mixed.

## Fixed (USD)

Rows used: 21655 of 21873 (excluded 0 below the minimum of 5.0 and 218 above the 99.0th percentile cap of 9000.0). Split: train 13859 / validation 3465 / test 4331.

| Model | Val RMSE (log) | Test MAE (USD) | Test RMSE (USD) | Test R² (USD) | Test MAE (log) | Test R² (log) |
|---|---|---|---|---|---|---|
| Baseline: training median (100.0) | - | 306.433 | 808.912 | -0.0947 | 1.3125 | -0.0048 |
| ridge (fit on train only) | 1.3627 | 273.864 | 747.586 | 0.065 | 1.0479 | 0.3075 |
| random_forest (fit on train only) | 1.3956 | 272.207 | 751.864 | 0.0543 | 1.0693 | 0.2752 |
| gradient_boosting (fit on train only) | 1.4029 | 277.257 | 752.89 | 0.0517 | 1.0858 | 0.2699 |

**Selected: ridge** (lowest validation RMSE on log1p(target)), refit on train+validation. Final test metrics: MAE 271.728, RMSE 742.218, R² 0.0784 (USD scale); MAE 1.0344, R² 0.3235 (log scale). Beats the median baseline on MAE: **yes**.

Prediction range: empirical 10th-90th percentile of test residuals in log space (multiplicative); empirical coverage on test = 0.8 (nominal 0.8).

## Hourly (USD/hour)

Rows used: 22728 of 22956 (excluded 0 below the minimum of 3.0 and 228 above the 99.0th percentile cap of 130.0). Split: train 14545 / validation 3637 / test 4546.

| Model | Val RMSE (log) | Test MAE (USD) | Test RMSE (USD) | Test R² (USD) | Test MAE (log) | Test R² (log) |
|---|---|---|---|---|---|---|
| Baseline: training median (22.5) | - | 14.026 | 20.98 | -0.042 | 0.5649 | -0.0128 |
| ridge (fit on train only) | 0.5672 | 11.228 | 17.284 | 0.2928 | 0.4399 | 0.3727 |
| random_forest (fit on train only) | 0.5756 | 11.344 | 17.627 | 0.2644 | 0.4459 | 0.3405 |
| gradient_boosting (fit on train only) | 0.5746 | 11.466 | 17.645 | 0.2629 | 0.4518 | 0.3443 |

**Selected: ridge** (lowest validation RMSE on log1p(target)), refit on train+validation. Final test metrics: MAE 11.156, RMSE 17.165, R² 0.3025 (USD scale); MAE 0.4373, R² 0.3793 (log scale). Beats the median baseline on MAE: **yes**.

Prediction range: empirical 10th-90th percentile of test residuals in log space (multiplicative); empirical coverage on test = 0.8 (nominal 0.8).

## Plain verdict

* fixed: R² 0.0784 on the USD scale and 0.3235 on the log scale -> LOW explanatory power; it beats the median baseline but most of the variation in budgets is not explained.
* hourly: R² 0.3025 on the USD scale and 0.3793 on the log scale -> LOW explanatory power; it beats the median baseline but most of the variation in budgets is not explained.

## How to read this

* R² on the USD scale is dominated by a few large budgets; the log-scale numbers describe typical (relative) error better.
* A low R² means the text/category/country features explain only part of what clients decide to pay. Treat estimates as a rough market reference, not a quote.
* Descriptions were stripped of the price trailer and every money amount before featurizing (target-leakage control, covered by `tests/test_budget.py`).
