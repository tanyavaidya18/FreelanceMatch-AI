"""
Cosine similarity and "most similar" retrieval (Phase 8).

THE MATHS IN ONE PARAGRAPH
--------------------------
Every job is a vector A of TF-IDF weights. The cosine similarity of two
vectors is the cosine of the angle between them:

                 A . B          sum(A_i * B_i)
   cos(A, B) = ---------- = ----------------------
               |A| * |B|     sqrt(sum A_i^2) * sqrt(sum B_i^2)

TF-IDF weights are never negative, so the score is between 0 (no words in
common) and 1 (same direction = same word profile). Because TfidfVectorizer
already scales every vector to length 1 (|A| = |B| = 1), the formula
simplifies to a plain dot product: cos(A, B) = A . B.

MEMORY: NO HUGE MATRIX
----------------------
Comparing all 50,473 jobs with each other would need a 50,473 x 50,473
matrix (~10 GB as float32). We never build it. For one query we compute ONE
sparse product (matrix @ query) -> one score per job (50k numbers). For many
queries, batch_top_k() works in small chunks and keeps only the top k of each.

This module only measures TEXT similarity. It is not the recommendation
engine (that is a later phase): there is no budget/experience scoring here.
"""

import logging
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)

DEFAULT_MIN_SCORE = 0.0       # only jobs sharing at least some vocabulary are returned


class SimilarityResult(NamedTuple):
    index: int        # row number in the model matrix
    job_id: str       # id of the job (string of api_jobs _id)
    score: float      # cosine similarity, 0.0 - 1.0


# ---------------------------------------------------------------------------
# Low-level scoring
# ---------------------------------------------------------------------------
def pairwise_cosine(vector_a, vector_b):
    """
    Cosine similarity of two sparse/dense vectors (any scale, no normalisation
    assumed). Returns a float in [0, 1]; 0.0 if either vector is all zeros.
    """
    a = sp.csr_matrix(vector_a)
    b = sp.csr_matrix(vector_b)
    norm_a = np.sqrt(a.multiply(a).sum())
    norm_b = np.sqrt(b.multiply(b).sum())
    if norm_a == 0 or norm_b == 0:
        return 0.0
    value = float(a.multiply(b).sum() / (norm_a * norm_b))
    return float(min(max(value, 0.0), 1.0))


def cosine_scores(query_vector, matrix):
    """
    Cosine similarity between ONE query vector and EVERY row of `matrix`.
    Returns a 1-D numpy array (one float32 score per row, clipped to [0, 1]).

    `matrix` rows must be L2-normalised, which is true for anything produced by
    TfidfVectorizer (the default norm). The query is normalised here, so a
    zero vector simply gives all-zero scores.
    """
    query = normalize(sp.csr_matrix(query_vector), norm="l2", copy=True)
    scores = (matrix @ query.T).toarray().ravel()
    return np.clip(scores, 0.0, 1.0)      # clip only removes float rounding (e.g. 1.0000001)


def top_k(scores, k, exclude_index=None, min_score=DEFAULT_MIN_SCORE):
    """
    Pick the k best (index, score) pairs, highest score first.
    * exclude_index : row to leave out (the job being compared against itself)
    * min_score     : scores <= this are not "similar" and are dropped, so the
                      list can be shorter than k - or empty - when nothing
                      meaningful matches. Ties are broken by lower row number.
    """
    if k <= 0:
        return []
    scores = np.asarray(scores, dtype=np.float32)
    candidates = np.flatnonzero(scores > min_score)
    if exclude_index is not None:
        candidates = candidates[candidates != exclude_index]
    if candidates.size == 0:
        return []
    if candidates.size > k:                       # cheap partial selection, then exact sort
        part = np.argpartition(-scores[candidates], k - 1)[:k]
        candidates = candidates[part]
    order = np.lexsort((candidates, -scores[candidates]))     # score desc, index asc
    return [(int(candidates[i]), float(scores[candidates[i]])) for i in order]


# ---------------------------------------------------------------------------
# Model-level helpers
# ---------------------------------------------------------------------------
def _results(model, pairs):
    return [SimilarityResult(index=i, job_id=model.job_ids[i], score=s) for i, s in pairs]


def _resolve_index(model, job):
    """Accept a row number (int) or a job id (str) and return a valid row number."""
    if isinstance(job, (int, np.integer)) and not isinstance(job, bool):
        index = int(job)
    else:
        index = model.index_of(job)
        if index is None:
            raise KeyError(f"Job id {job!r} is not in the TF-IDF model.")
    if not 0 <= index < model.n_documents:
        raise IndexError(f"Row {index} is outside the model (0..{model.n_documents - 1}).")
    return index


def job_similarity(model, job_a, job_b):
    """Cosine similarity between two specific jobs (row numbers or job ids)."""
    a = model.matrix[_resolve_index(model, job_a)]
    b = model.matrix[_resolve_index(model, job_b)]
    return pairwise_cosine(a, b)


def similar_jobs(model, job, k=5, min_score=DEFAULT_MIN_SCORE):
    """
    The k jobs most similar to `job` (row number or job id).
    The job itself is never included. Returns a list of SimilarityResult,
    best first; may be shorter than k (or empty) if few jobs share vocabulary.
    """
    index = _resolve_index(model, job)
    scores = cosine_scores(model.matrix[index], model.matrix)
    return _results(model, top_k(scores, k, exclude_index=index, min_score=min_score))


def similar_to_text(model, text, k=5, min_score=DEFAULT_MIN_SCORE):
    """
    The k jobs most similar to a piece of PROCESSED text (same format as Phase 7
    `processed_text`, e.g. from ml.profile_text.prepare_profile_text).
    Empty text, or text with no word the model knows, returns [].
    """
    if not text or not str(text).strip():
        return []
    query = model.transform(str(text))
    if query.nnz == 0:                         # none of the words are in the vocabulary
        return []
    scores = cosine_scores(query, model.matrix)
    return _results(model, top_k(scores, k, min_score=min_score))


def batch_top_k(model, jobs, k=5, min_score=DEFAULT_MIN_SCORE, chunk_size=250):
    """
    Top-k similar jobs for MANY jobs at once, without a full similarity matrix.
    Works in chunks of `chunk_size` rows (250 x 50k float32 ~ 50 MB per chunk).
    Returns {row_index: [SimilarityResult, ...]}.
    """
    indices = [_resolve_index(model, j) for j in jobs]
    output = {}
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start:start + chunk_size]
        block = (model.matrix[chunk] @ model.matrix.T).toarray()
        block = np.clip(block, 0.0, 1.0)
        for row, index in enumerate(chunk):
            output[index] = _results(model, top_k(block[row], k, exclude_index=index, min_score=min_score))
    return output


# ---------------------------------------------------------------------------
# Explainability helper (Phase 11)
# ---------------------------------------------------------------------------
def _feature_names(model):
    """Vocabulary as an array, built once per model object (it has ~50,000 entries)."""
    names = getattr(model, "_feature_names_cache", None)
    if names is None:
        names = model.vectorizer.get_feature_names_out()
        model._feature_names_cache = names
    return names


def shared_terms(model, text_a, text_b, k=5):
    """
    WHICH WORDS make two texts similar?  Returns up to k dicts {"term", "share"}, biggest first.

    Cosine similarity is a sum over terms:  cos(A, B) = sum_i A_i * B_i  (the vectors are
    L2-normalised). Each term's product A_i * B_i is exactly how much of the similarity it
    is responsible for, so `share` = (A_i * B_i) / cos(A, B) is that term's fraction of the
    score. Terms that appear in only one text contribute 0 and are never listed.
    Returns [] when either text is empty, has no word known to the model, or they share none.
    """
    if model is None or not text_a or not text_b:
        return []
    a, b = model.transform(str(text_a)), model.transform(str(text_b))
    if a.nnz == 0 or b.nnz == 0:
        return []
    product = a.multiply(b).tocsr()
    total = float(product.sum())
    if product.nnz == 0 or total <= 0:
        return []
    names = _feature_names(model)
    order = np.argsort(-product.data, kind="stable")[:k]
    return [{"term": str(names[product.indices[i]]), "share": float(product.data[i] / total)} for i in order]
