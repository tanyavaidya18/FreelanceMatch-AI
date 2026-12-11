"""
Saving, loading and rebuilding the TF-IDF model (Phase 8).

ARTIFACTS (written to ml/artifacts/ - NOT committed to Git, see .gitignore)
----------------------------------------------------------------------------
tfidf_vectorizer.joblib   the fitted TfidfVectorizer (vocabulary + IDF weights)
tfidf_matrix.npz          the sparse job x term matrix (scipy format)
job_ids.json              job_ids[i] = id of the job stored in matrix row i
model_meta.json           when/how the model was built (config, sizes, versions,
                          fingerprint of the Phase 7 data it was built from)

THE FLASK APP NEVER RETRAINS
----------------------------
`get_model()` only LOADS the saved artifacts (once, then keeps them in memory).
If they do not exist it raises ModelNotTrainedError telling you the command to
run. Training happens only when you run:   python ml/train_model.py

WHEN TO REBUILD
---------------
Run `python ml/train_model.py` again whenever Phase 7 output changes. It
compares a fingerprint of `ml_processed_jobs` with the one stored in
model_meta.json and rebuilds only if they differ (use --force to always rebuild).
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import scipy.sparse as sp
import sklearn

from ml.tfidf_vectorizer import (
    DEFAULT_CONFIG, PROCESSED_COLLECTION, current_signature,
    fit_tfidf, load_processed_corpus,
)

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
VECTORIZER_FILE = "tfidf_vectorizer.joblib"
MATRIX_FILE = "tfidf_matrix.npz"
JOB_IDS_FILE = "job_ids.json"
META_FILE = "model_meta.json"
MODEL_FORMAT_VERSION = 1


class ModelNotTrainedError(RuntimeError):
    """Raised when saved model artifacts are missing or unreadable."""


@dataclass
class TfidfModel:
    """A fitted TF-IDF model: vectorizer + job x term matrix + row -> job id map."""
    vectorizer: object
    matrix: sp.csr_matrix
    job_ids: list
    metadata: dict = field(default_factory=dict)
    _index: dict = field(default=None, init=False, repr=False)

    @property
    def n_documents(self):
        return self.matrix.shape[0]

    @property
    def n_features(self):
        return self.matrix.shape[1]

    def index_of(self, job_id):
        """Row number of a job id (string), or None if the job is not in the model."""
        if self._index is None:
            self._index = {jid: i for i, jid in enumerate(self.job_ids)}
        return self._index.get(str(job_id))

    def transform(self, texts):
        """Vectorize new processed text(s) with the SAME vocabulary/IDF weights."""
        if isinstance(texts, str):
            texts = [texts]
        return self.vectorizer.transform(texts)


def _paths(artifact_dir):
    directory = Path(artifact_dir or ARTIFACT_DIR)
    return directory, {
        "vectorizer": directory / VECTORIZER_FILE,
        "matrix": directory / MATRIX_FILE,
        "job_ids": directory / JOB_IDS_FILE,
        "meta": directory / META_FILE,
    }


def model_exists(artifact_dir=None):
    _, paths = _paths(artifact_dir)
    return all(p.exists() for p in paths.values())


def _atomic_write(final_path, writer):
    """Write to a temp file first, then rename, so a crash never leaves a half-written model."""
    final_path = Path(final_path)
    tmp = final_path.with_name("_tmp_" + final_path.name)
    writer(tmp)
    os.replace(tmp, final_path)


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_model(model, artifact_dir=None):
    directory, paths = _paths(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)

    _atomic_write(paths["vectorizer"], lambda p: joblib.dump(model.vectorizer, p, compress=3))
    _atomic_write(paths["matrix"], lambda p: sp.save_npz(p, model.matrix, compressed=True))
    _atomic_write(paths["job_ids"], lambda p: Path(p).write_text(json.dumps(model.job_ids), encoding="utf-8"))
    _atomic_write(paths["meta"], lambda p: Path(p).write_text(json.dumps(model.metadata, indent=2), encoding="utf-8"))
    logger.info("Model saved to %s", directory)
    return directory


def load_model(artifact_dir=None):
    """Load a saved model. Raises ModelNotTrainedError with instructions if unavailable."""
    directory, paths = _paths(artifact_dir)
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise ModelNotTrainedError(
            f"No trained TF-IDF model found in {directory} (missing: {', '.join(missing)}).\n"
            "Train it first:\n    python ml/train_model.py"
        )
    try:
        vectorizer = joblib.load(paths["vectorizer"])
        matrix = sp.load_npz(paths["matrix"]).tocsr()
        job_ids = json.loads(paths["job_ids"].read_text(encoding="utf-8"))
        metadata = json.loads(paths["meta"].read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelNotTrainedError(
            f"Saved model in {directory} could not be read ({exc}).\n"
            "Rebuild it:\n    python ml/train_model.py --force"
        ) from exc

    if matrix.shape[0] != len(job_ids):
        raise ModelNotTrainedError(
            f"Saved model is inconsistent ({matrix.shape[0]} matrix rows vs {len(job_ids)} job ids). "
            "Rebuild it:\n    python ml/train_model.py --force"
        )
    saved_version = metadata.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        logger.warning("Model was built with scikit-learn %s but %s is installed; "
                       "if anything looks wrong, rebuild with: python ml/train_model.py --force",
                       saved_version, sklearn.__version__)
    return TfidfModel(vectorizer=vectorizer, matrix=matrix, job_ids=job_ids, metadata=metadata)


_MODEL_CACHE = {}


def get_model(artifact_dir=None, reload=False):
    """
    Return the saved model, loading it from disk only the first time
    (then served from memory). Never trains. Use reload=True after retraining.
    """
    key = str(Path(artifact_dir or ARTIFACT_DIR).resolve())
    if reload or key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_model(artifact_dir)
    return _MODEL_CACHE[key]


# ---------------------------------------------------------------------------
# Staleness + training
# ---------------------------------------------------------------------------
def is_model_stale(db, artifact_dir=None, config=DEFAULT_CONFIG,
                   collection_name=PROCESSED_COLLECTION, limit=None):
    """
    Compare the saved model with the current Phase 7 data and TF-IDF settings.
    Returns (stale: bool, reason: str).
    """
    if not model_exists(artifact_dir):
        return True, "no saved model"
    _, paths = _paths(artifact_dir)
    try:
        # only the small JSON file is read here - not the big matrix
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    except Exception as exc:
        return True, f"saved model metadata unreadable ({exc})"
    if meta.get("format_version") != MODEL_FORMAT_VERSION:
        return True, "model format changed"
    if meta.get("config") != config.as_dict():
        return True, "TF-IDF settings changed"
    if meta.get("source_limit") != limit:
        return True, "different --limit than the saved model"
    if meta.get("data_signature") != current_signature(db, collection_name, limit):
        return True, "ml_processed_jobs changed since the model was built"
    return False, "model is up to date"


def train_and_save(db, config=DEFAULT_CONFIG, artifact_dir=None,
                   collection_name=PROCESSED_COLLECTION, limit=None, force=False):
    """
    Build (or rebuild) the model from Phase 7 output and save it.
    Returns (model, trained: bool). trained=False means the existing model was
    already up to date and nothing was done.
    Reads `ml_processed_jobs` only - nothing in MongoDB is written or changed.
    """
    if not force:
        stale, reason = is_model_stale(db, artifact_dir, config, collection_name, limit)
        if not stale:
            logger.info("Skipping training: %s.", reason)
            return load_model(artifact_dir), False
        logger.info("Training needed: %s.", reason)

    job_ids, texts, signature = load_processed_corpus(db, collection_name, limit)
    vectorizer, matrix = fit_tfidf(texts, config)

    metadata = {
        "format_version": MODEL_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_collection": collection_name,
        "source_limit": limit,
        "n_documents": int(matrix.shape[0]),
        "n_features": int(matrix.shape[1]),
        "nnz": int(matrix.nnz),
        "empty_rows": int((matrix.getnnz(axis=1) == 0).sum()),
        "dtype": str(matrix.dtype),
        "config": config.as_dict(),
        "data_signature": signature,
        "sklearn_version": sklearn.__version__,
    }
    model = TfidfModel(vectorizer=vectorizer, matrix=matrix, job_ids=job_ids, metadata=metadata)
    save_model(model, artifact_dir)
    return model, True
