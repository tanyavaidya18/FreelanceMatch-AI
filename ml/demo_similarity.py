"""
Demo: show the most similar jobs for a job or for a piece of text.
(Useful for your presentation - it prints REAL results from the saved model.)

    python ml/demo_similarity.py                          # 3 random jobs, top 5 each
    python ml/demo_similarity.py --job-id <source_id>     # similar to one specific job
    python ml/demo_similarity.py --text "python flask mongodb api developer" --top 10

This is plain TEXT similarity. It is not the recommendation engine (later phase).
"""

import argparse
import os
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.model_utils import ModelNotTrainedError, load_model
from ml.preprocessing import clean_text, tokenize
from ml.similarity import similar_jobs, similar_to_text


def _titles(db, job_ids):
    """job_id (string) -> (title, category) from ml_processed_jobs, in ONE query."""
    from bson import ObjectId
    from bson.errors import InvalidId

    keys = {}
    for jid in job_ids:
        try:
            keys[ObjectId(jid)] = jid
        except (InvalidId, TypeError):
            keys[jid] = jid
    found = {}
    for doc in db["ml_processed_jobs"].find({"source_id": {"$in": list(keys)}}, {"source_id": 1, "title": 1, "category": 1}):
        found[keys[doc["source_id"]]] = (doc.get("title"), doc.get("category"))
    return found


def _print_results(db, results):
    if not results:
        print("   (no similar jobs found)")
        return
    info = _titles(db, [r.job_id for r in results])
    for rank, r in enumerate(results, 1):
        title, category = info.get(r.job_id, ("?", "?"))
        print(f"   {rank:>2}. {r.score:.3f}  {str(title)[:62]:<62}  [{category}]")


def main():
    parser = argparse.ArgumentParser(description="Show similar jobs from the TF-IDF model")
    parser.add_argument("--job-id", help="source_id of a job in the model")
    parser.add_argument("--text", help="free text to match against all jobs")
    parser.add_argument("--top", type=int, default=5, help="how many results (default 5)")
    parser.add_argument("--count", type=int, default=3, help="how many random jobs to show when no --job-id/--text")
    parser.add_argument("--seed", type=int, default=7, help="random seed for the random demo")
    args = parser.parse_args()

    from utils.db import get_db, test_connection
    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()

    try:
        model = load_model()
    except ModelNotTrainedError as exc:
        print(exc)
        sys.exit(1)
    print(f"Model: {model.n_documents} jobs x {model.n_features} features\n")

    if args.text:
        processed = " ".join(tokenize(clean_text(args.text)))
        print(f'Jobs most similar to the text: "{args.text}"')
        print(f"   (processed as: {processed})")
        _print_results(db, similar_to_text(model, processed, k=args.top))
        return

    if args.job_id:
        indices = [model.index_of(args.job_id)]
        if indices[0] is None:
            print(f"Job id {args.job_id} is not in the model.")
            sys.exit(1)
    else:
        random.seed(args.seed)
        indices = random.sample(range(model.n_documents), min(args.count, model.n_documents))

    for index in indices:
        job_id = model.job_ids[index]
        title, category = _titles(db, [job_id]).get(job_id, ("?", "?"))
        print(f"Query job: {title}  [{category}]")
        _print_results(db, similar_jobs(model, index, k=args.top))
        print()


if __name__ == "__main__":
    main()
