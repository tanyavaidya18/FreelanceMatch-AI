"""
Train (or rebuild) the TF-IDF model from Phase 7 output.

    python ml/train_model.py              # trains only if needed
    python ml/train_model.py --check      # just say whether the model is up to date
    python ml/train_model.py --force      # always rebuild
    python ml/train_model.py --limit 2000 # experiment on the first 2000 processed jobs

SAFETY: this script only READS `ml_processed_jobs` (and counts `api_jobs`).
It writes nothing to MongoDB - the only files written are in ml/artifacts/.
"""

import argparse
import logging
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.model_utils import ARTIFACT_DIR, is_model_stale, train_and_save
from ml.tfidf_vectorizer import DEFAULT_CONFIG, PROCESSED_COLLECTION, Phase7MissingError

EXPECTED_API_JOBS = 53058
TECH_TERMS = ["python", "javascript", "react", "node.js", "c++", "c#", ".net", "asp.net",
              "machine learning", "wordpress", "front-end", "web3"]


def print_model_summary(model, trained, seconds=None):
    meta = model.metadata
    n, d = model.matrix.shape
    nnz = model.matrix.nnz
    mem = (model.matrix.data.nbytes + model.matrix.indices.nbytes + model.matrix.indptr.nbytes) / 1e6
    vocab = model.vectorizer.vocabulary_

    print("\n" + "=" * 62)
    print("PHASE 8 - TF-IDF MODEL" + ("" if trained else "  (existing model, not retrained)"))
    print("=" * 62)
    print(f"Processed jobs (matrix rows) ..... {n}")
    print(f"Vector dimensions (features) ..... {d}")
    print(f"Matrix shape ..................... {n} x {d}")
    print(f"Non-zero values .................. {nnz}  (density {100.0 * nnz / (n * d):.4f}%)")
    print(f"Sparse matrix memory ............. {mem:.1f} MB ({model.matrix.dtype})")
    print(f"Empty rows (no known terms) ...... {meta.get('empty_rows')}")
    print(f"Settings ......................... {meta.get('config')}")
    if seconds is not None:
        print(f"Training time .................... {seconds:.1f}s")
    present = [t for t in TECH_TERMS if t in vocab]
    print(f"Technical terms kept in vocabulary: {', '.join(present) if present else '(none of the sample terms)'}")
    print(f"Saved in ......................... {ARTIFACT_DIR}")
    print(f"Built at ......................... {meta.get('created_at')}")
    print("=" * 62)


def main():
    parser = argparse.ArgumentParser(description="Train the Phase 8 TF-IDF model")
    parser.add_argument("--force", action="store_true", help="rebuild even if the model looks up to date")
    parser.add_argument("--check", action="store_true", help="only report whether the model is up to date")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N processed jobs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from utils.db import get_db, test_connection
    print("Connecting to MongoDB...")
    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()
    print(f"MongoDB connection successful.\nDatabase: {db.name}")

    api_count = db["api_jobs"].count_documents({})
    print(f"api_jobs documents: {api_count}" +
          ("  (matches the expected 53,058)" if api_count == EXPECTED_API_JOBS else f"  (WARNING: expected {EXPECTED_API_JOBS})"))

    try:
        if args.check:
            stale, reason = is_model_stale(db, limit=args.limit)
            print(f"Model status: {'REBUILD NEEDED' if stale else 'OK'} - {reason}")
            sys.exit(1 if stale else 0)

        start = time.time()
        model, trained = train_and_save(db, DEFAULT_CONFIG, limit=args.limit, force=args.force)
        print_model_summary(model, trained, time.time() - start if trained else None)
    except Phase7MissingError as exc:
        print(f"\nPHASE 7 OUTPUT MISSING: {exc}")
        sys.exit(1)

    after = db["api_jobs"].count_documents({})
    print(f"api_jobs documents after training: {after} "
          f"({'unchanged' if after == api_count else 'CHANGED - investigate!'})")


if __name__ == "__main__":
    main()
