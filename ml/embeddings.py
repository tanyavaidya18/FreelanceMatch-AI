"""
Text embeddings for the semantic recommender (Phase 16).

TWO BACKENDS, ONE INTERFACE
---------------------------
  "sentence-transformers"  a pretrained neural model (default sentence-transformers/all-MiniLM-L6-v2, 384 dims).
                           Imported lazily, loaded ONCE per process, used only when the package is installed and
                           the model can be loaded (needs a one-off download from HuggingFace). Vectors are L2
                           normalised (normalize_embeddings=True) so cosine similarity = dot product.
  "lsa"                    Latent Semantic Analysis: TF-IDF (words + word pairs) followed by a truncated SVD to
                           128-256 dimensions. Needs NO download and no GPU. It captures word CO-OCCURRENCE
                           ("flask" and "django" appear in similar jobs) but it is a weaker, corpus-specific
                           model than a pretrained transformer. It is the offline fallback AND the backend that the
                           evaluation in this repository was able to run (see reports/semantic_evaluation.md).

Every embedder reports `.backend` (and `.model_name`); every stored vector set, cache row and report carries it,
so numbers produced by one backend are never presented as another's.

STORAGE (ml/artifacts/, git-ignored)
------------------------------------
  emb_<tag>.npy         dataset embeddings, rows = jobs (float16 or float32), loaded memory-mapped
  emb_<tag>_ids.json    ids[i] = id of the job in row i
  emb_<tag>_meta.json   backend, model, dim, dtype, row count, created_at, fingerprint of the source
  lsa_model.joblib      the fitted LSA pipeline (only for the lsa backend)
<tag> is "lsa" or "st".

NEVER A FULL N x N MATRIX: top_k_chunked / batch_top_k walk the catalogue in chunks and keep only k results per
query, so 53,058 jobs need O(chunk x queries) memory, not 53,058 x 53,058.
"""

import hashlib
import importlib.util
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import Config

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
BACKEND_ST = "sentence-transformers"
BACKEND_LSA = "lsa"
FORMAT_VERSION = 1
LSA_FILE = "lsa_model.joblib"


class EmbeddingUnavailable(RuntimeError):
    """The requested backend cannot be used (package missing, model not downloadable, artifacts missing)."""


def tag_for(backend):
    return "st" if backend == BACKEND_ST else "lsa"


def prep_text(text):
    """Same cleaning as Phase 7 / the TF-IDF side (lower-case, no HTML/URLs, stop words removed)."""
    from ml.preprocessing import clean_text, tokenize
    return " ".join(tokenize(clean_text(text or "")))


def text_hash(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:32]


def l2_normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        norm = np.linalg.norm(matrix)
        return matrix / norm if norm > 0 else matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


# ---------------------------------------------------------------------------
# Backend 1: Sentence-Transformers
# ---------------------------------------------------------------------------
class SentenceTransformerEmbedder:
    backend = BACKEND_ST

    def __init__(self, model_name=None, model=None, batch_size=64):
        """`model` may be injected (tests pass a fake object with an .encode() method)."""
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()
        self.dim = None

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if importlib.util.find_spec("sentence_transformers") is None:
                        raise EmbeddingUnavailable("The 'sentence-transformers' package is not installed "
                                                   "(pip install -r requirements-ml.txt).")
                    try:
                        from sentence_transformers import SentenceTransformer
                        self._model = SentenceTransformer(self.model_name)
                    except Exception as exc:            # offline, bad name, corrupted cache ...
                        raise EmbeddingUnavailable(f"Could not load model '{self.model_name}': {exc}") from exc
        return self._model

    def embed(self, texts, batch_size=None):
        """texts -> float32 array (n, dim), rows L2-normalised. Empty text gives a zero vector."""
        model = self._load()
        texts = [t if isinstance(t, str) else "" for t in texts]
        vectors = model.encode(texts, batch_size=batch_size or self.batch_size, normalize_embeddings=True,
                               show_progress_bar=False, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        for i, text in enumerate(texts):                 # an empty text has no meaning: do not match it with anything
            if not text.strip():
                vectors[i] = 0.0
        self.dim = vectors.shape[1]
        return vectors

    def info(self):
        return {"backend": self.backend, "model": self.model_name, "dim": self.dim}


# ---------------------------------------------------------------------------
# Backend 2: LSA (TF-IDF + truncated SVD)
# ---------------------------------------------------------------------------
class LSAEmbedder:
    backend = BACKEND_LSA

    def __init__(self, n_components=192, max_features=40_000, min_df=3, vectorizer=None, svd=None, meta=None):
        self.n_components = n_components
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer = vectorizer
        self.svd = svd
        self.meta = meta or {}
        self.model_name = f"tfidf-svd-{n_components}"

    @property
    def dim(self):
        return int(self.svd.components_.shape[0]) if self.svd is not None else self.n_components

    @property
    def is_fitted(self):
        return self.vectorizer is not None and self.svd is not None

    def fit(self, texts, seed=13):
        """Fit on PRE-PROCESSED texts (Phase 7 format). Returns the dataset embeddings of those texts."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        started = time.time()
        vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                     min_df=self.min_df if len(texts) > 50 else 1, max_df=0.5,
                                     max_features=self.max_features, sublinear_tf=True, dtype=np.float32)
        tfidf = vectorizer.fit_transform(texts)
        components = max(2, min(self.n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        svd = TruncatedSVD(n_components=components, algorithm="randomized", n_iter=5, random_state=seed)
        reduced = svd.fit_transform(tfidf)
        self.vectorizer, self.svd = vectorizer, svd
        self.n_components = components
        self.model_name = f"tfidf-svd-{components}"
        self.meta = {"fitted_on": len(texts), "vocabulary": int(tfidf.shape[1]), "fit_seconds": round(time.time() - started, 1),
                     "explained_variance": float(svd.explained_variance_ratio_.sum())}
        logger.info("LSA fitted: %d docs, %d terms -> %d dims in %.1fs", len(texts), tfidf.shape[1], components,
                    time.time() - started)
        return l2_normalize(reduced)

    def embed(self, texts, batch_size=5000):
        """texts (already pre-processed) -> float32 (n, dim), L2-normalised; texts with no known word -> zero vector."""
        if not self.is_fitted:
            raise EmbeddingUnavailable("The LSA model is not fitted. Run: python ml/build_embeddings.py --backend lsa")
        texts = [t if isinstance(t, str) else "" for t in texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            tfidf = self.vectorizer.transform(chunk)
            part = l2_normalize(self.svd.transform(tfidf))
            part[tfidf.getnnz(axis=1) == 0] = 0.0
            out[start:start + len(chunk)] = part
        return out

    def info(self):
        return {"backend": self.backend, "model": self.model_name, "dim": self.dim, **self.meta}

    def save(self, directory=None):
        import joblib
        directory = Path(directory or ARTIFACT_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / ("_tmp_" + LSA_FILE)
        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd, "meta": self.meta,
                     "n_components": self.n_components, "format": FORMAT_VERSION}, tmp, compress=3)
        os.replace(tmp, directory / LSA_FILE)

    @classmethod
    def load(cls, directory=None):
        import joblib
        path = Path(directory or ARTIFACT_DIR) / LSA_FILE
        if not path.exists():
            raise EmbeddingUnavailable(f"No LSA model at {path}. Run: python ml/build_embeddings.py --backend lsa")
        try:
            data = joblib.load(path)
            return cls(n_components=data["n_components"], vectorizer=data["vectorizer"], svd=data["svd"], meta=data.get("meta"))
        except Exception as exc:
            raise EmbeddingUnavailable(f"LSA model unreadable ({exc}). Rebuild it.") from exc


# ---------------------------------------------------------------------------
# Process-wide singleton (models are loaded once, never per request)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_instances = {}            # (backend, artifact_dir) -> embedder
_failures = {}             # (backend, artifact_dir) -> error message (do not retry on every request)


def reset_embedders():
    with _lock:
        _instances.clear()
        _failures.clear()


def register_embedder(embedder, artifact_dir=None):
    """Install an embedder object (used by tests and by the evaluation script)."""
    with _lock:
        _instances[(embedder.backend, str(artifact_dir or ARTIFACT_DIR))] = embedder


def _build(backend, artifact_dir):
    if backend == BACKEND_ST:
        embedder = SentenceTransformerEmbedder()
        embedder._load()                                    # fail now, not on the first request
        return embedder
    if backend == BACKEND_LSA:
        return LSAEmbedder.load(artifact_dir)
    raise EmbeddingUnavailable(f"Unknown embedding backend '{backend}'.")


def get_embedder(backend=None, artifact_dir=None):
    """
    The shared embedder for `backend` (default Config.EMBEDDING_BACKEND). "auto" tries sentence-transformers first
    (only if installed), then LSA. Returns None when nothing is usable or Config.SEMANTIC_ENABLED is off - callers must
    then fall back to TF-IDF (see services/hybrid_service). Never raises.
    """
    if not Config.SEMANTIC_ENABLED:
        return None
    backend = (backend or Config.EMBEDDING_BACKEND or "auto").lower()
    candidates = [BACKEND_ST, BACKEND_LSA] if backend == "auto" else [backend]
    directory = str(artifact_dir or ARTIFACT_DIR)
    for name in candidates:
        key = (name, directory)
        with _lock:
            if key in _instances:
                return _instances[key]
            if key in _failures:
                continue
        if backend == "auto" and name == BACKEND_ST and importlib.util.find_spec("sentence_transformers") is None:
            continue                                         # not installed: skip silently, no import cost
        try:
            embedder = _build(name, directory)
        except EmbeddingUnavailable as exc:
            logger.info("Embedding backend '%s' unavailable: %s", name, exc)
            with _lock:
                _failures[key] = str(exc)
            continue
        with _lock:
            _instances[key] = embedder
        return embedder
    return None


# ---------------------------------------------------------------------------
# Dataset embedding store (.npy + ids + meta), memory-mapped
# ---------------------------------------------------------------------------
class EmbeddingStore:
    """Rows of `matrix` are embeddings, `ids[i]` is the job id of row i. `matrix` is a read-only memmap when loaded."""

    def __init__(self, matrix, ids, meta):
        self.matrix, self.ids, self.meta = matrix, ids, meta
        self._index = None

    @property
    def backend(self):
        return self.meta.get("backend")

    def index_of(self, job_id):
        if self._index is None:
            self._index = {j: i for i, j in enumerate(self.ids)}
        return self._index.get(str(job_id))

    @staticmethod
    def paths(backend, directory=None):
        directory = Path(directory or ARTIFACT_DIR)
        tag = tag_for(backend)
        return {"npy": directory / f"emb_{tag}.npy", "ids": directory / f"emb_{tag}_ids.json",
                "meta": directory / f"emb_{tag}_meta.json", "progress": directory / f"emb_{tag}_progress.json"}

    @classmethod
    def exists(cls, backend, directory=None):
        return all(cls.paths(backend, directory)[k].exists() for k in ("npy", "ids", "meta"))

    @classmethod
    def load(cls, backend, directory=None, mmap=True):
        paths = cls.paths(backend, directory)
        if not cls.exists(backend, directory):
            raise EmbeddingUnavailable(f"No {backend} embeddings in {paths['npy'].parent}. "
                                       f"Run: python ml/build_embeddings.py --backend {backend}")
        try:
            matrix = np.load(paths["npy"], mmap_mode="r" if mmap else None)
            ids = json.loads(paths["ids"].read_text(encoding="utf-8"))
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        except Exception as exc:
            raise EmbeddingUnavailable(f"Saved embeddings unreadable ({exc}). Rebuild them.") from exc
        if matrix.shape[0] != len(ids):
            raise EmbeddingUnavailable("Saved embeddings are inconsistent (rows != ids). Rebuild them.")
        if meta.get("backend") != backend:
            raise EmbeddingUnavailable(f"Embeddings were built with '{meta.get('backend')}', not '{backend}'.")
        return cls(matrix, ids, meta)

    @classmethod
    def save(cls, matrix, ids, meta, backend, directory=None):
        paths = cls.paths(backend, directory)
        paths["npy"].parent.mkdir(parents=True, exist_ok=True)
        tmp = paths["npy"].with_name("_tmp_" + paths["npy"].name)
        with open(tmp, "wb") as handle:
            np.save(handle, matrix)
        os.replace(tmp, paths["npy"])
        paths["ids"].write_text(json.dumps([str(i) for i in ids]), encoding="utf-8")
        meta = {**meta, "backend": backend, "rows": int(matrix.shape[0]), "dim": int(matrix.shape[1]),
                "dtype": str(matrix.dtype), "format": FORMAT_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


_stores = {}


def get_store(backend, directory=None, reload=False):
    """Memory-mapped dataset embeddings, opened once per process. None when not built."""
    key = (backend, str(directory or ARTIFACT_DIR))
    with _lock:
        if reload:
            _stores.pop(key, None)
        if key not in _stores:
            try:
                _stores[key] = EmbeddingStore.load(backend, directory)
            except EmbeddingUnavailable as exc:
                logger.info("%s", exc)
                return None
        return _stores[key]


def embed_in_batches(embedder, texts, batch_size=256, dtype=np.float16, out_path=None, progress=None,
                     progress_every=10, resume_from=0, prepared=True):
    """
    Embed many texts in batches. With `out_path` the result is written into a .npy memmap batch by batch and a
    progress callback is called, so a crash can be RESUMED (`resume_from` = rows already written, file must exist).
    Without `out_path` a regular array is returned. Texts are used as given when `prepared` (Phase 7 format).
    """
    n = len(texts)
    sample = embedder.embed([texts[0] if texts else ""], batch_size=1)
    dim = sample.shape[1]
    if out_path is not None:
        mode = "r+" if resume_from and Path(out_path).exists() else "w+"
        target = np.lib.format.open_memmap(out_path, mode=mode, dtype=dtype, shape=(n, dim))
    else:
        target = np.zeros((n, dim), dtype=dtype)
    done = resume_from
    batches = 0
    for start in range(resume_from, n, batch_size):
        chunk = texts[start:start + batch_size]
        chunk = chunk if prepared else [prep_text(t) for t in chunk]
        target[start:start + len(chunk)] = embedder.embed(chunk).astype(dtype)
        done = start + len(chunk)
        batches += 1
        if progress and batches % progress_every == 0:
            progress(done, n)
        if out_path is not None and batches % progress_every == 0:
            target.flush()
    if out_path is not None:
        target.flush()
    if progress:
        progress(n, n)
    return target


# ---------------------------------------------------------------------------
# Chunked retrieval (no N x N matrix)
# ---------------------------------------------------------------------------
def batch_top_k(matrix, queries, k=10, chunk=20_000, exclude=None):
    """
    Cosine top-k for several queries against a (possibly memory-mapped, float16) catalogue.
    `matrix` rows and `queries` rows must be L2-normalised (dot product = cosine).
    Returns (indices, scores): two (n_queries, k') arrays sorted best first (k' = min(k, n_rows)).
    `exclude` = optional set of row numbers never returned.
    Memory: O(chunk x n_queries), never O(rows x rows).
    """
    queries = np.asarray(queries, dtype=np.float32)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    n_rows = matrix.shape[0]
    k = max(1, min(k, n_rows))
    best_scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
    best_index = np.full((len(queries), k), -1, dtype=np.int64)
    exclude = np.fromiter(exclude, dtype=np.int64) if exclude else None
    for start in range(0, n_rows, chunk):
        block = np.asarray(matrix[start:start + chunk], dtype=np.float32)          # float16 -> float32 only per chunk
        sims = block @ queries.T                                                  # (chunk, n_queries)
        if exclude is not None:
            inside = exclude[(exclude >= start) & (exclude < start + len(block))] - start
            sims[inside, :] = -np.inf
        take = min(k, len(block))
        part = np.argpartition(-sims, take - 1, axis=0)[:take]                    # (take, n_queries)
        cand_scores = np.take_along_axis(sims, part, axis=0).T                    # (n_queries, take)
        cand_index = (part + start).T
        merged_scores = np.concatenate([best_scores, cand_scores], axis=1)
        merged_index = np.concatenate([best_index, cand_index], axis=1)
        keep = np.argpartition(-merged_scores, k - 1, axis=1)[:, :k]
        best_scores = np.take_along_axis(merged_scores, keep, axis=1)
        best_index = np.take_along_axis(merged_index, keep, axis=1)
    order = np.argsort(-best_scores, axis=1)
    best_scores = np.take_along_axis(best_scores, order, axis=1)
    best_index = np.take_along_axis(best_index, order, axis=1)
    valid = np.isfinite(best_scores)
    best_index = np.where(valid, best_index, -1)
    return best_index, best_scores


def top_k_chunked(matrix, query, k=10, chunk=20_000, exclude=None):
    """Single-query version of batch_top_k: returns (indices, scores) 1-D arrays, invalid slots removed."""
    idx, scores = batch_top_k(matrix, np.asarray(query, dtype=np.float32).reshape(1, -1), k, chunk, exclude)
    keep = idx[0] >= 0
    return idx[0][keep], scores[0][keep]


# ---------------------------------------------------------------------------
# Cache for platform entities (freelancers / projects) in MongoDB `embedding_cache`
# ---------------------------------------------------------------------------
def cached_embeddings(db, embedder, entity_type, items):
    """
    items = [(entity_id, text)] with text already pre-processed. Returns (vectors float32 (n, dim), stats).
    A row is re-embedded ONLY when (entity_type, entity_id, backend) is missing or its stored text hash differs;
    unchanged text is read back from MongoDB. Vectors are stored as float16 lists (small documents).
    """
    backend = embedder.backend
    stats = {"hits": 0, "misses": 0}
    if not items:
        return np.zeros((0, getattr(embedder, "dim", 0) or 0), dtype=np.float32), stats
    ids = [str(i) for i, _ in items]
    hashes = [text_hash(t) for _, t in items]
    stored = {row["entity_id"]: row for row in db.embedding_cache.find(
        {"entity_type": entity_type, "backend": backend, "entity_id": {"$in": ids}})}
    vectors = [None] * len(items)
    missing = []
    for i, (eid, h) in enumerate(zip(ids, hashes)):
        row = stored.get(eid)
        if row and row.get("text_hash") == h and row.get("model") == embedder.model_name:
            vectors[i] = np.asarray(row["vector"], dtype=np.float32)
            stats["hits"] += 1
        else:
            missing.append(i)
    if missing:
        fresh = embedder.embed([items[i][1] for i in missing])
        now = datetime.now(timezone.utc)
        for pos, i in enumerate(missing):
            vec = fresh[pos]
            vectors[i] = vec
            db.embedding_cache.update_one(
                {"entity_type": entity_type, "entity_id": ids[i], "backend": backend},
                {"$set": {"text_hash": hashes[i], "model": embedder.model_name,
                          "vector": [float(x) for x in vec.astype(np.float16)], "dim": int(len(vec)), "updated_at": now},
                 "$setOnInsert": {"created_at": now}},
                upsert=True)
        stats["misses"] = len(missing)
    return np.vstack(vectors).astype(np.float32), stats


# ---------------------------------------------------------------------------
# Small in-memory TTL cache for computed recommendation lists
# ---------------------------------------------------------------------------
class TTLCache:
    """Thread-safe, size-bounded cache. Keys include a content hash, so a changed profile/project is a different key."""

    def __init__(self, ttl=None, max_items=500, clock=time.time):
        self.ttl = Config.RECOMMENDATION_CACHE_TTL if ttl is None else ttl
        self.max_items, self.clock = max_items, clock
        self._data, self._lock = {}, threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            row = self._data.get(key)
            if row and self.clock() - row[0] <= self.ttl:
                self.hits += 1
                return row[1]
            if row:
                del self._data[key]
            self.misses += 1
            return None

    def set(self, key, value):
        if self.ttl <= 0:
            return
        with self._lock:
            if len(self._data) >= self.max_items:
                oldest = min(self._data, key=lambda k: self._data[k][0])
                del self._data[oldest]
            self._data[key] = (self.clock(), value)

    def clear(self):
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0
