# Phase 16 - Semantic and hybrid recommendations

Adds embeddings-based matching next to the Phase 8-10 TF-IDF recommender. The TF-IDF engine is untouched and remains the
baseline and the fallback.

## Files
| File | Role |
|---|---|
| `ml/embeddings.py` | Embedder backends, singleton registry, memory-mapped store, chunked top-k, `embedding_cache` helper, TTL cache |
| `ml/build_embeddings.py` | Resumable batch builder for the 53,058-row dataset (writes only `ml/artifacts/`, git-ignored) |
| `ml/evaluate_semantic.py` | Proxy evaluation TF-IDF vs semantic vs hybrid; writes `reports/semantic_evaluation.{json,md}` |
| `services/hybrid_service.py` | Scoring, explanations, personalisation, cold start, notification helper, report access |
| `routes/recommend_ai.py` | Blueprint `recommend_bp`, prefix `/ai-recommendations` |
| `templates/ai_recs_*.html`, `_ai_recs_status.html`, `static/js/ai_recs.js`, `static/css/ai_recs.css` | UI |
| `tests/test_semantic.py` | 40 tests (no network) |

## Backends
* `sentence-transformers` (`Config.EMBEDDING_MODEL`, default `sentence-transformers/all-MiniLM-L6-v2`): lazy import, loaded once per
  process under a lock, used only if the package is installed AND the model loads. Vectors are L2-normalised.
* `lsa`: TF-IDF (1-2 grams) + truncated SVD (default 128 dims). No download. A weaker, corpus-specific model; it is the real fallback.
* `EMBEDDING_BACKEND=auto` (default) tries sentence-transformers, then LSA. Every vector set, cache row, result and report records its backend.

## Build and evaluate
```
python ml/build_embeddings.py --backend lsa                   # CSV or ml_processed_jobs; add --resume to continue, --dtype float32
python ml/build_embeddings.py --backend sentence-transformers # needs requirements-ml.txt + a one-off model download
python ml/evaluate_semantic.py                                # LSA, ~1000 queries, ~40 s
python ml/evaluate_semantic.py --backend sentence-transformers  # run this on a machine that can download the model
```
Artifacts: `emb_<lsa|st>.npy` (float16 by default, loaded memory-mapped), `_ids.json`, `_meta.json` (backend, dim, dtype,
fingerprint, id kind), `lsa_model.joblib`. IDs are `api_jobs._id` (source `db`) or the posting link = `external_id` (source `csv`);
the service reads `id_kind` from the meta file. A 53,058 x 53,058 matrix is never built: retrieval is a chunked top-k.

## Scoring
`base = sum(w_i * s_i) / sum(w_i)` over the AVAILABLE components (a missing signal is left out, never counted as 0).

| Component | Score | Weight |
|---|---|---|
| tfidf | `min(1, cosine / 0.5)` | 0.20 |
| semantic | `min(1, cosine / SEMANTIC_FULL[backend])` (lsa 0.80, st 0.60: assumptions) | 0.30 |
| skills | matched / required skills (Phase 9 code) | 0.30 |
| experience | years vs level (Phase 9 code; not defined for dataset jobs) | 0.10 |
| budget | hourly rate vs hourly budget, currency-aware (dataset jobs USD, platform INR, converted with the approximate `USD_TO_INR`); fixed prices not compared | 0.10 |

Weights are design choices, not learned. Modes: `tfidf` (TF-IDF cosine only), `semantic` (embedding cosine only), `hybrid` (all).
**Personalisation (hybrid only):** `final = min(1, base + 0.10 * affinity)`; affinity = `min(1, cos(candidate, interest)/SEMANTIC_FULL)`,
interest = weighted mean embedding of applied (weight 1.0) and saved (0.5) items (`saved_projects`: `user_id`, `project_id` or `job_id`); without embeddings,
skill Jaccard. Applied projects are hidden. **Cold start:** an empty profile gets most-applied / newest open projects (or newest dataset postings), labelled `cold_start`.
**Degradation:** `mode_used` is one of `hybrid`, `hybrid_no_semantic`, `hybrid_no_tfidf`, `semantic`, `tfidf`, `basic`, `cold_start`, with `warnings`.

## Service API (`services/hybrid_service.py`)
`recommend_projects_for_freelancer(user_id, k=10, mode="hybrid", source="projects"|"jobs")`, `recommend_freelancers_for_project(project_id, k, mode)`,
`recommend_for_cold_start(user_id, k)`, `explain(rec)`, `latest_semantic_report()`, `save_semantic_report()` (copy into `evaluation_reports`, `kind="semantic"`,
stored without a top-level `generated_at` so the Phase 13 page keeps its own latest report), `notify_new_recommendations(user_id)` (at most one per 24 h, type `recommendation`), `status()`, `clear_cache()`.
They return an envelope dict (`recommendations`, `mode_requested`, `mode_used`, `backend`, `warnings`, `cold_start`, `weights`, ...).

## Routes
| Method / path | Endpoint | Who |
|---|---|---|
| GET `/ai-recommendations/` (`source`, `mode`, `page`) | `recommend.index` | freelancer (own list), client (project picker) |
| GET `/ai-recommendations/project/<id>` | `recommend.project` | owning client or admin (404 unknown, 403 other's) |
| GET `/ai-recommendations/api/freelancer`, `/api/project/<id>` | `recommend.api_freelancer`, `recommend.api_project` | JSON, rate-limited (30/min) |
| POST `/ai-recommendations/api/save` | `recommend.api_save` | freelancer; CSRF; toggles `saved_projects` |

## Collections and settings
`embedding_cache` (entity_type, entity_id, backend, text_hash, model, vector float16), `saved_projects`, `notifications`, `evaluation_reports`.
Env: `SEMANTIC_ENABLED`, `EMBEDDING_BACKEND`, `EMBEDDING_MODEL`, `RECOMMENDATION_CACHE_TTL`, `USD_TO_INR`, `DEFAULT_CURRENCY`.

## Evaluation (see `reports/semantic_evaluation.md` for the real numbers)
A PROXY evaluation: same protocol and labels as `ml/evaluate_tfidf.py` (labels derived from dataset Category / listed Skills, held-out split), not human judgements.
Only the LSA backend was run here; the sentence-transformers model cannot be downloaded in the build sandbox, so no number exists for it
(its code path is tested with a mocked model only).

## Limitations
* Proxy labels; coverage and recall depend on how many labelled items exist per query.
* Hybrid gains over TF-IDF on LSA are small and their MRR confidence intervals overlap; LSA alone is slightly below TF-IDF.
* Live hybrid also uses experience, budget and personalisation, which the offline protocol cannot measure.
* Weights and `SEMANTIC_FULL` are assumptions. Freelancer `hourly_rate` is assumed to be in `DEFAULT_CURRENCY`.
* Result cache and rate limits are per process. No UI exists yet to save dataset jobs other than the toggle on these pages.
