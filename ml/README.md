# ml/ — Phase 7: Machine Learning Data Preprocessing

This folder prepares the real Upwork job postings (`api_jobs`) for the
recommendation engine that will be built in later phases.

> **Status:** Phase 7 (preprocessing) and Phase 8 (TF-IDF + cosine similarity) are
> implemented. There is **no recommendation engine** yet: Phase 8 only measures how
> similar two *texts* are. Nothing in this folder claims that recommendations work.

## What it does

```
api_jobs  (53,058 original documents - READ ONLY, never modified)
   │
   ▼  ml/preprocess_dataset.py
   │    1. split the job text from the metadata the scrape glued on the end
   │    2. clean text (HTML entities, URLs, e-mails, spaces, lowercase)
   │    3. tokenize + remove stop words (technical terms are kept)
   │    4. drop empty / too-short records, drop duplicates
   │    5. extract skills with a dictionary, read the posting's own Category/Skills text
   ▼
ml_processed_jobs  (new collection, one document per unique, usable job)
```

## Files

| File | Purpose |
|---|---|
| `skill_extractor.py` | Skill dictionary (`SKILL_DICTIONARY`) + regex matcher. To support a new skill, add one line. |
| `preprocessing.py` | Pure functions (no MongoDB): `clean_text`, `tokenize`, `split_description`, `parse_trailer`, `preprocess_job`. Reusable in later phases. |
| `preprocess_dataset.py` | MongoDB pipeline + command line tool + summary + integrity check. |
| `../test_phase7.py` | Tests (see below). |

## How to run (Windows, from the project root, MongoDB running)

```text
.\venv\Scripts\activate
python ml/preprocess_dataset.py --dry-run     # computes everything, writes nothing
python ml/preprocess_dataset.py               # real run -> fills ml_processed_jobs
python -m unittest test_phase7 -v             # tests
```

Other options: `--limit 500` (first 500 jobs only), `--rebuild` (empties
`ml_processed_jobs` first — `api_jobs` is never touched),
`--skip-integrity-check` (skips the before/after fingerprint of `api_jobs`).

## What the dataset really looks like (and why parsing was needed)

The CSV has **no** `skills` or `category` column. Each description ends with
metadata glued on with no spaces, repeated skills included:

```
...job text.Budget: $500Posted On: February 17, 2024 09:09 UTCCategory: Social Media MarketingSkills:Facebook Advertising, Google AdsSkills: Facebook Advertising, Google AdsCountry: Portugalclick to apply
```

So the pipeline separates the **job text** (used for TF-IDF text and skill
extraction) from the **trailer** (read only for the posting's own labels).

## Fields stored in `ml_processed_jobs`

| Field | Meaning |
|---|---|
| `source_id` | `_id` of the original `api_jobs` document (unique key → re-runs never duplicate) |
| `external_id`, `source_url` | Upwork link from the original record |
| `title` | cleaned, lower-case title |
| `cleaned_description` | job text only (metadata trailer removed), cleaned, lower-case |
| `processed_text` | title + description tokens, stop words removed, space-separated → **input for TF-IDF in Phase 8** |
| `token_count` | number of tokens in `processed_text` |
| `extracted_skills`, `skill_count` | skills found in title/description by the dictionary (canonical names, e.g. `Node.js`) |
| `listed_skills` | skills the **posting itself** lists after `Skills:` (copied verbatim, de-duplicated) |
| `category`, `category_source` | the posting's own `Category:` text; `category_source` is `"posting_text"`, or both are `null` if absent |
| `country` | from `api_jobs.location` (originally the CSV `country` column); `null` if missing |
| `job_type` | `HOURLY` / `FIXED` from `is_hourly`; `null` when `is_hourly` is missing (not guessed) |
| `budget`, `hourly_low`, `hourly_high` | numbers from the original record; `null` when missing |
| `published_date` | parsed to a real date/time (`null` if unparseable) |
| `preprocessing_version`, `created_at` | bookkeeping |

`extracted_skills` and `listed_skills` are deliberately **separate** so that
nothing is mixed up and neither is presented as an original CSV column.

## Design decisions (good viva answers)

* **Duplicates** = same *title + description text* after cleaning. The metadata
  trailer (which contains the posting timestamp) is ignored, otherwise reposts
  look different. Title alone is **not** used: 6,698 rows repeat a title that an
  earlier row already has, but most are different jobs (e.g. "Data Entry"). The first occurrence
  (lowest `_id`) is kept, so results are the same on every run.
* **No stemming / lemmatization.** Stemmers damage technical words
  (`pandas → panda`) and need an extra package. We have no evaluation yet that
  shows stemming would help; this can be revisited in the evaluation phase.
* **Stop words** use a small built-in list (no NLTK needed). Words like `go`
  stay because they can be programming languages.
* **Technical terms are preserved:** `c++`, `c#`, `.net`, `node.js`, `asp.net`,
  `front-end`, `web3` survive tokenization. Pure numbers and single letters
  are dropped.
* **Ambiguous words** (`excel`, `swift`, `rust`, `go`, `react`, `ml`, `agile`)
  are only accepted in safe forms (e.g. `microsoft excel`, `golang`,
  `150 ml` is *not* Machine Learning). See `ALIAS_PATTERNS`.

## Using the result in Phase 8 (preview, not implemented)

`processed_text` is already space-separated tokens, so TF-IDF can use
`TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)`
to keep tokens like `c++` and `node.js` intact.

## Tests (`test_phase7.py`)

* **27 pure tests – no MongoDB needed:** cleaning, missing/empty values, tokenizer,
  description parsing, skill extraction (positive + false-positive cases), duplicate
  key, record building.
* **MongoDB tests (auto-skipped if MongoDB is off):** connection; `api_jobs` has
  exactly 53,058 documents; `api_jobs` fingerprint unchanged by preprocessing;
  `api_jobs` still identical to the CSV; processed documents saved; skills not
  invented; re-run creates no duplicates; unsafe target names refused; dry run
  writes nothing. They write only to temporary `ml_test_*` collections and delete
  them afterwards.

## Known limitations

* **English / Latin script only.** 23 postings written in Russian, Greek or
  Arabic (some with garbled encoding) are rejected as "too short". Mixed-language
  postings keep only their Latin-script words.
* **Skill dictionary coverage.** Only the 142 skills in `SKILL_DICTIONARY` can be
  found; about 60 % of postings (virtual assistance, writing, data entry…) have no
  dictionary skill. Use `listed_skills` for those. A few false positives/misses are
  still possible (e.g. "git" in "git co-pilot").
* **Glued words.** Some words are joined in the source (`developerWe`). They are
  not split automatically because splitting camel-case would break names such as
  `JavaScript` and `GitHub`.
* **Text-based duplicates** merge reposts that differ only in date; in some of
  these groups budget or country differ, and only the first posting is kept.
* `ml_processed_jobs` is created by the pipeline itself (not in `init_db.py`).


---

# Phase 8 — TF-IDF vectorization & cosine similarity

Input: the cleaned text in `ml_processed_jobs` (Phase 7). Output: a saved model
that can answer *"which jobs are most similar to this job / this text?"*.
**Phase 7 must be run first.** If `ml_processed_jobs` is empty, training stops
with a message telling you to run Phase 7 — it never builds a replacement.

## Commands

```text
.\venv\Scripts\activate
pip install -r requirements.txt                  # adds scikit-learn
python ml/preprocess_dataset.py                  # Phase 7 (only if not done yet)
python ml/train_model.py                         # train (skips if already up to date)
python ml/train_model.py --check                 # is the saved model up to date?
python ml/train_model.py --force                 # always rebuild
python ml/demo_similarity.py                     # show real similar jobs
python ml/demo_similarity.py --text "python flask mongodb api developer" --top 10
python -m unittest ml.test_similarity -v         # Phase 8 tests
```

## Files

| File | Purpose |
|---|---|
| `tfidf_vectorizer.py` | TF-IDF settings (`TfidfConfig`), `fit_tfidf()`, reads `ml_processed_jobs` (read-only) |
| `similarity.py` | `similar_jobs()`, `similar_to_text()`, `batch_top_k()`, `pairwise_cosine()` |
| `model_utils.py` | save / load / cache (`get_model()`), staleness check, `train_and_save()` |
| `profile_text.py` | freelancer profile -> text in the same format as job text |
| `train_model.py`, `demo_similarity.py` | command-line tools |
| `test_similarity.py` | tests |
| `artifacts/` | saved model files (git-ignored, rebuilt locally) |

## How TF-IDF works (simple version)

A computer cannot compare sentences, but it can compare numbers. TF-IDF turns each
job into a list of numbers, one per word (or word pair) in the vocabulary.

* **TF (term frequency)** — how often a word appears *in this job*. We use
  `1 + ln(tf)` so repeating a word 20 times does not count 20 times more.
* **IDF (inverse document frequency)** — how *rare* the word is across all jobs.
  `idf = ln((1 + N) / (1 + df)) + 1`, where N = number of jobs and df = number of
  jobs containing the word. "python" (rare) scores higher than "developer" (everywhere).
* **Weight = TF x IDF**, then the whole vector is scaled to length 1 (L2 normalisation)
  so long and short jobs can be compared fairly.

Most weights are zero, so we store only the non-zero ones (a *sparse matrix*).

## How cosine similarity works (with a real example)

Treat each job as an arrow (vector). Cosine similarity is the cosine of the angle
between two arrows:

```
                  A . B            sum(A_i x B_i)
cos(A, B) = ---------------- = ------------------------------
              |A| x |B|        sqrt(sum A_i^2) x sqrt(sum B_i^2)
```

Weights are never negative, so the result is between **0** (no words in common)
and **1** (identical word profile). Because our vectors already have length 1,
this is just the dot product.

Example (output of the real code, `ml/test_similarity.py` checks the same formulas):

```
A = "python flask api"        B = "python django api"        C = "logo design branding"
N = 3 jobs.  df: python=2, api=2, everything else=1
idf(python) = idf(api) = ln(4/3)+1 = 1.2877      idf(flask) = idf(django) = ... = ln(4/2)+1 = 1.6931

A raw = [python 1.2877, flask 1.6931, api 1.2877]  -> length sqrt(6.183) = 2.4866
A normalised: python 0.5179, flask 0.6809, api 0.5179
B normalised: python 0.5179, django 0.6809, api 0.5179
C normalised: logo 0.5774, design 0.5774, branding 0.5774

cos(A,B) = 0.5179x0.5179 (python) + 0.5179x0.5179 (api) = 0.5363   -> related (2 shared words)
cos(A,C) = 0                                                      -> unrelated (no shared words)
```

## Settings used and why (measured on the real 50,473 processed jobs)

| Setting | Value | Reason |
|---|---|---|
| `tokenizer` | `str.split`, `lowercase=False` | Phase 7 text is already clean tokens; keeps `c++`, `c#`, `node.js`, `.net` |
| `ngram_range` | (1, 2) | word pairs like "machine learning" carry meaning |
| `min_df` / `max_df` | 3 / 0.5 | drop one-off words and words in over half of all jobs |
| `max_features` | 50,000 | bounds memory (the vocabulary reaches this cap, so rarer terms are dropped) |
| `sublinear_tf` | True | `1 + ln(tf)` |
| `dtype` | float32 | half the memory |

Measured: fitting peaks at about 730 MB RAM (training time only); the saved sparse
matrix is about 32 MB in memory and 22 MB on disk. Loading the saved model takes
about 1.4 s. Unigram-only would use 27,466 features but loses word pairs.

## No giant similarity matrix

All-pairs similarity for 50,473 jobs would need a 50,473 x 50,473 matrix
(about 10 GB as float32). We never build it: one query is a single sparse product
(`matrix @ vector`, about 17 ms), and `batch_top_k()` handles many queries in small
chunks, keeping only the top k of each.

## Saved model and rebuilding

The Flask app never trains. `get_model()` only **loads** `ml/artifacts/*` (once,
then from memory) and raises `ModelNotTrainedError` with the command to run if
they are missing. `train_model.py` stores a fingerprint of `ml_processed_jobs` and
the settings; it rebuilds only when either changes (or with `--force`).
Artifacts are git-ignored and tied to the scikit-learn version, so each machine builds its own.

## Freelancer profile text (preparation only)

`profile_text.prepare_profile_text(profile)` uses the real `freelancers` fields:
`professional_title`, `category`, `skills`, `bio`, `portfolio`. Same cleaning as jobs.
`experience_years` is a number, so it is **returned separately**, not put into the text.
Portfolio items are only URLs today (no description field exists), so they add nothing.
`hourly_rate`, `location`, `availability` are filters, not text.

## Phase 8 limitations

* **Lexical, not semantic.** It matches shared words only: "car" and "automobile" are
  unrelated to it. Short or generic postings (e.g. "science communications") get low
  scores (about 0.15) and loosely related neighbours.
* **Scores are relative.** Over 500 random real jobs the best match had median
  similarity 0.28 (quartiles 0.23 / 0.39). Do not treat 0.5 as "50% match".
  `min_score` is available; a sensible threshold is a Phase 9 decision.
* **Near-duplicates remain.** About 0.5% of sampled jobs have a partner scoring >= 0.999
  (reposts differing by one word). Phase 7 removes exact duplicates only.
* Non-English text and glued words (Phase 7 limits) also affect results.
* The 50,000-feature cap drops rarer terms.
* Profile text and job text are only comparable if both use the same cleaning (they do).
