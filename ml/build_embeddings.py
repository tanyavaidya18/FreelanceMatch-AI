"""
Batch builder for the dataset embeddings (Phase 16). Resumable. Writes ONLY into ml/artifacts/ (git-ignored).

    python ml/build_embeddings.py --backend lsa                       # offline, ~1-3 min for 53,058 postings
    python ml/build_embeddings.py --backend sentence-transformers     # needs the package + a one-off model download
    python ml/build_embeddings.py --backend lsa --source csv          # read dataset/upwork-jobs.csv (no MongoDB needed)
    python ml/build_embeddings.py --backend lsa --source db           # read ml_processed_jobs (Phase 7 output)
    python ml/build_embeddings.py --resume                            # continue an interrupted run
    python ml/build_embeddings.py --dtype float32 --limit 5000        # bigger vectors / smoke test

SOURCES (the text is the Phase 7 `processed_text`, the same text the TF-IDF model sees)
  db   ml_processed_jobs; row ids = api_jobs _id (same ids as the TF-IDF model)          id_kind = "source_id"
  csv  the original CSV run through the real Phase 7 preprocessing (read-only);           id_kind = "external_id"
       row ids = the posting link, which is api_jobs.external_id
  auto db when it holds documents, otherwise csv.
The CSV file and api_jobs are only ever READ.

RESUME: while running, vectors are written batch by batch into emb_<tag>.partial.npy and a progress file records
how many rows are done plus a fingerprint of the input texts. `--resume` continues only if the fingerprint, backend,
dtype and row count are identical; otherwise it starts over. The final emb_<tag>.npy is swapped in atomically.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml import embeddings as emb                       # noqa: E402

logger = logging.getLogger("build_embeddings")
CSV_PATH = os.path.join(ROOT, "dataset", "upwork-jobs.csv")


def load_texts(source="auto", limit=None, csv_path=CSV_PATH, db=None):
    """Returns (ids, texts, id_kind, source_used). Texts are Phase 7 processed texts."""
    if source in ("auto", "db"):
        try:
            from utils.db import get_db
            db = db if db is not None else get_db()
            if db.ml_processed_jobs.estimated_document_count() > 0:
                from ml.tfidf_vectorizer import load_processed_corpus
                ids, texts, _ = load_processed_corpus(db, limit=limit)
                return ids, texts, "source_id", "db"
        except Exception as exc:
            if source == "db":
                raise SystemExit(f"Could not read ml_processed_jobs: {exc}")
            logger.info("MongoDB source not usable (%s); using the CSV.", exc)
        if source == "db":
            raise SystemExit("ml_processed_jobs is empty. Run python ml/preprocess_dataset.py first, or use --source csv.")
    from ml.evaluate_tfidf import load_records
    records, stats = load_records(csv_path, limit)
    logger.info("CSV: %s", stats)
    ids = [r.get("external_id") or f"row:{r['_key']}" for r in records]
    return ids, [r["processed_text"] for r in records], "external_id", "csv"


def fingerprint(ids, texts):
    digest = hashlib.sha256()
    for i, t in zip(ids, texts):
        digest.update(f"{i}\x00{len(t)}\x00".encode("utf-8"))
        digest.update(t[:64].encode("utf-8", "ignore"))
    return digest.hexdigest()[:24]


def build(backend, ids, texts, id_kind, source_used, directory=None, dtype="float16", dim=128, batch_size=None,
          resume=False, force=False, progress_print=True):
    """Build and save one backend's embeddings. Returns the meta dict."""
    directory = directory or emb.ARTIFACT_DIR
    paths = emb.EmbeddingStore.paths(backend, directory)
    os.makedirs(directory, exist_ok=True)
    fp = fingerprint(ids, texts)
    np_dtype = np.float16 if dtype == "float16" else np.float32

    if not force and not resume and emb.EmbeddingStore.exists(backend, directory):
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fp and meta.get("dtype") == str(np.dtype(np_dtype)):
            logger.info("Embeddings for '%s' are up to date (fingerprint match). Use --force to rebuild.", backend)
            return meta

    started = time.time()
    if backend == emb.BACKEND_LSA:
        model_file = os.path.join(directory, emb.LSA_FILE)
        embedder = None
        if resume and os.path.exists(model_file):
            try:
                embedder = emb.LSAEmbedder.load(directory)
                if embedder.meta.get("corpus_fingerprint") != fp:
                    embedder = None
            except emb.EmbeddingUnavailable:
                embedder = None
        if embedder is None:
            embedder = emb.LSAEmbedder(n_components=dim)
            embedder.fit(texts)
            embedder.meta["corpus_fingerprint"] = fp
            embedder.save(directory)
        batch_size = batch_size or 5000
    elif backend == emb.BACKEND_ST:
        embedder = emb.SentenceTransformerEmbedder()
        try:
            embedder._load()
        except emb.EmbeddingUnavailable as exc:
            raise SystemExit(f"sentence-transformers backend unavailable: {exc}")
        batch_size = batch_size or 128
    else:
        raise SystemExit(f"Unknown backend '{backend}'")

    partial = paths["npy"].with_name(f"emb_{emb.tag_for(backend)}.partial.npy")
    progress_file = paths["progress"]
    resume_from = 0
    if resume and partial.exists() and progress_file.exists():
        try:
            state = json.loads(progress_file.read_text(encoding="utf-8"))
            if (state.get("fingerprint") == fp and state.get("backend") == backend and state.get("dtype") == str(np.dtype(np_dtype))
                    and state.get("rows") == len(texts)):
                resume_from = int(state.get("done", 0))
                logger.info("Resuming at row %d of %d", resume_from, len(texts))
        except Exception:
            resume_from = 0

    def report(done, total):
        progress_file.write_text(json.dumps({"fingerprint": fp, "backend": backend, "dtype": str(np.dtype(np_dtype)),
                                             "rows": total, "done": done}), encoding="utf-8")
        if progress_print:
            print(f"  {done}/{total} rows ({100 * done / max(total, 1):.0f}%)  {time.time() - started:.0f}s", flush=True)

    emb.embed_in_batches(embedder, texts, batch_size=batch_size, dtype=np_dtype, out_path=str(partial), progress=report,
                         progress_every=5, resume_from=resume_from, prepared=True)
    os.replace(partial, paths["npy"])
    paths["ids"].write_text(json.dumps([str(i) for i in ids]), encoding="utf-8")
    matrix = np.load(paths["npy"], mmap_mode="r")
    meta = {**embedder.info(), "backend": backend, "rows": int(matrix.shape[0]), "dim": int(matrix.shape[1]),
            "dtype": str(matrix.dtype), "format": emb.FORMAT_VERSION, "id_kind": id_kind, "source": source_used,
            "fingerprint": fp, "build_seconds": round(time.time() - started, 1),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}
    paths["meta"].write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    if progress_file.exists():
        progress_file.unlink()
    emb.reset_embedders()
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=[emb.BACKEND_LSA, emb.BACKEND_ST], default=emb.BACKEND_LSA)
    parser.add_argument("--source", choices=["auto", "db", "csv"], default="auto")
    parser.add_argument("--csv", default=CSV_PATH)
    parser.add_argument("--limit", type=int, default=None, help="only the first N postings (smoke test)")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--dim", type=int, default=128, help="LSA dimensions")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ids, texts, id_kind, used = load_texts(args.source, args.limit, args.csv)
    print(f"{len(texts)} postings from '{used}' (id kind: {id_kind}); backend: {args.backend}")
    meta = build(args.backend, ids, texts, id_kind, used, args.out_dir, args.dtype, args.dim, args.batch_size,
                 args.resume, args.force)
    print(json.dumps({k: meta[k] for k in ("backend", "model", "rows", "dim", "dtype", "source", "build_seconds") if k in meta}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
