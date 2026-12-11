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
