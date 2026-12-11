"""
TF-IDF vectorization for FreelanceMatch (Phase 8).

WHAT THIS FILE DOES (simple version)
------------------------------------
1. load_processed_corpus()  reads the cleaned text that Phase 7 stored in the
                            `ml_processed_jobs` collection (read-only).
2. fit_tfidf()              learns a vocabulary + word weights (TF-IDF) from that
                            text and turns every job into a sparse vector.

WHY THESE SETTINGS?  (chosen by measuring on the real 50,473 processed jobs)
-------------------------------------------------------------------------
tokenizer=str.split, lowercase=False
    Phase 7 already produced clean, lower-case, space-separated tokens.
    Splitting on spaces keeps technical tokens intact: "c++", "c#", "node.js",
    ".net". (scikit-learn's default tokenizer would destroy them.)
ngram_range=(1, 2)
    Single words AND word pairs. Pairs such as "machine learning",
    "web design" or "social media" carry meaning that single words lose.
min_df=3
    Ignore terms found in fewer than 3 jobs (typos, one-off words).
max_df=0.5
    Ignore terms found in more than half of all jobs (too common to help).
max_features=50000
    Keep only the 50,000 most frequent remaining terms -> bounded memory.
sublinear_tf=True
    Use 1 + ln(tf) instead of raw tf, so a word repeated 20 times does not
    count 20x more than a word used once.
dtype=float32
    Half the memory of float64; plenty of precision for similarity scores.
norm="l2" (default)
    Every vector has length 1, so cosine similarity = a simple dot product.

Nothing in this module touches `api_jobs`, and nothing is written to MongoDB.
"""

import hashlib
import logging
import time
from dataclasses import dataclass, asdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

PROCESSED_COLLECTION = "ml_processed_jobs"


class Phase7MissingError(RuntimeError):
    """Raised when the Phase 7 output collection is missing or empty."""


@dataclass(frozen=True)
class TfidfConfig:
    """All tunable TF-IDF settings in one place (stored with the saved model)."""
    max_features: int = 50_000
    ngram_range: tuple = (1, 2)
    min_df: int = 3
    max_df: float = 0.5
    sublinear_tf: bool = True

    def as_dict(self):
        data = asdict(self)
        data["ngram_range"] = list(self.ngram_range)     # JSON-friendly
        return data


DEFAULT_CONFIG = TfidfConfig()


# ---------------------------------------------------------------------------
# Safe text handling
# ---------------------------------------------------------------------------
def normalize_text(value):
    """Return a safe string: None / NaN / non-text become '' ; spaces squeezed."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.split())


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def build_vectorizer(config=DEFAULT_CONFIG):
    """Create an (unfitted) TfidfVectorizer from a TfidfConfig."""
    return TfidfVectorizer(
        tokenizer=str.split,          # Phase 7 text is already space-separated tokens
        token_pattern=None,           # (silences the "token_pattern is unused" warning)
        lowercase=False,              # Phase 7 already lower-cased everything
        ngram_range=tuple(config.ngram_range),
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        dtype=np.float32,
    )


def fit_tfidf(texts, config=DEFAULT_CONFIG):
    """
    Fit TF-IDF on a list of processed texts.

    Returns (vectorizer, matrix) where matrix is a scipy CSR sparse matrix of
    shape (number_of_texts, vocabulary_size). Row i belongs to texts[i].

    * Empty / missing texts are kept (so row numbers stay aligned with job ids);
      they simply become all-zero rows with zero similarity to everything.
    * Raises ValueError with a clear message if there is nothing to learn from.
    """
    cleaned = [normalize_text(t) for t in texts]
    usable = sum(1 for t in cleaned if t)
    if usable == 0:
        raise ValueError("Cannot fit TF-IDF: every document is empty.")

    vectorizer = build_vectorizer(config)
    start = time.time()
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError as exc:       # e.g. min_df/max_df removed every term
        raise ValueError(
            f"TF-IDF fitting failed ({exc}). The min_df/max_df settings may be "
            f"too strict for a corpus of {usable} usable documents."
        ) from exc

    # Older scikit-learn versions keep every pruned term in `stop_words_`;
    # that can be huge and is useless for us, so drop it before saving.
    if getattr(vectorizer, "stop_words_", None) is not None:
        vectorizer.stop_words_ = None

    matrix = matrix.tocsr().astype(np.float32, copy=False)
    logger.info("TF-IDF fitted: %d documents (%d empty) x %d features in %.1fs",
                matrix.shape[0], matrix.shape[0] - usable, matrix.shape[1], time.time() - start)
    return vectorizer, matrix


# ---------------------------------------------------------------------------
# Loading Phase 7 output
# ---------------------------------------------------------------------------
class SignatureBuilder:
    """
    Builds a short fingerprint of the Phase 7 output (ids + token counts +
    preprocessing version). If it changes, the saved model is out of date.
    It is a cheap heuristic: it detects added/removed jobs and changed text
    length without re-reading every word.
    """
    def __init__(self):
        self._hash = hashlib.sha256()
        self.count = 0

    def add(self, doc):
        line = f"{doc.get('source_id')}|{doc.get('token_count')}|{doc.get('preprocessing_version')}\n"
        self._hash.update(line.encode("utf-8"))
        self.count += 1

    def result(self):
        return {"count": self.count, "hash": self._hash.hexdigest()}


def _require_processed_collection(db, collection_name):
    collection = db[collection_name]
    total = collection.count_documents({})
    if total == 0:
        raise Phase7MissingError(
            f"Collection '{collection_name}' is missing or empty, so there is nothing to "
            "vectorize. Phase 7 must be run first:\n"
            "    python ml/preprocess_dataset.py"
        )
    return collection, total


def current_signature(db, collection_name=PROCESSED_COLLECTION, limit=None):
    """Cheap query (no text) used to decide whether the saved model is stale."""
    collection, _ = _require_processed_collection(db, collection_name)
    cursor = collection.find({}, {"source_id": 1, "token_count": 1, "preprocessing_version": 1}).sort("_id", 1)
    if limit:
        cursor = cursor.limit(limit)
    builder = SignatureBuilder()
    for doc in cursor:
        builder.add(doc)
    return builder.result()


def load_processed_corpus(db, collection_name=PROCESSED_COLLECTION, limit=None):
    """
    Read job ids + processed text from `ml_processed_jobs` in ONE query.
    Returns (job_ids, texts, signature) with job_ids[i] <-> texts[i].
    job_ids are strings of the original api_jobs _id (the `source_id` field).
    Read-only.
    """
    collection, total = _require_processed_collection(db, collection_name)
    cursor = collection.find(
        {}, {"source_id": 1, "processed_text": 1, "token_count": 1, "preprocessing_version": 1}
    ).sort("_id", 1)
    if limit:
        cursor = cursor.limit(limit)

    job_ids, texts = [], []
    missing = 0
    builder = SignatureBuilder()
    for doc in cursor:
        builder.add(doc)
        text = normalize_text(doc.get("processed_text"))
        if not text:
            missing += 1
        job_ids.append(str(doc.get("source_id")))
        texts.append(text)

    if missing:
        logger.warning("%d of %d processed documents have no text (kept as empty rows).", missing, len(texts))
    logger.info("Loaded %d processed jobs from '%s'.", len(texts), collection_name)
    return job_ids, texts, builder.result()
