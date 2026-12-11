"""
Phase 7 pipeline: api_jobs  ->  (clean, dedupe, extract skills)  ->  ml_processed_jobs

SAFETY RULES BUILT INTO THIS FILE
---------------------------------
* api_jobs is only ever READ (find). There is no insert/update/delete on it.
* Only the collection named `ml_processed_jobs` (or another name starting with
  "ml_") is written to. The code refuses any other target name.
* Before and after the run we compute a fingerprint (SHA-256) of every
  api_jobs document and compare them, so you can SEE that nothing changed.
* Re-running is safe: documents are upserted using `source_id` (the _id of the
  api_jobs document) as the key, so no duplicates are ever created.

RUN IT (from the project root, MongoDB running, venv active)
------------------------------------------------------------
    python ml/preprocess_dataset.py                # real run
    python ml/preprocess_dataset.py --dry-run      # compute stats, write nothing
    python ml/preprocess_dataset.py --limit 500    # only first 500 source docs
    python ml/preprocess_dataset.py --rebuild      # empty ml_processed_jobs first,
                                                   # then rebuild it (api_jobs untouched)
"""

import argparse
import hashlib
import os
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymongo import UpdateOne

from ml.preprocessing import preprocess_job

SOURCE_COLLECTION = "api_jobs"
TARGET_COLLECTION = "ml_processed_jobs"
EXPECTED_SOURCE_COUNT = 53058      # rows in dataset/upwork-jobs.csv (verified in Phase 1/2)

# Only fetch the fields preprocessing needs (faster, less memory).
SOURCE_PROJECTION = {
    "external_id": 1, "source_url": 1, "title": 1, "description": 1,
    "location": 1, "country": 1, "is_hourly": 1, "budget": 1,
    "hourly_low": 1, "hourly_high": 1, "published_date": 1,
}


# ---------------------------------------------------------------------------
# Integrity fingerprint (read-only)
# ---------------------------------------------------------------------------
def fingerprint_collection(collection):
    """
    Return (document_count, sha256_hex) covering EVERY field of EVERY document,
    read in _id order. If even one character of one document changes, the hash
    changes. Used to prove api_jobs was not modified.
    """
    digest = hashlib.sha256()
    count = 0
    for doc in collection.find({}).sort("_id", 1):
        digest.update(repr(sorted(doc.items(), key=lambda kv: kv[0])).encode("utf-8"))
        count += 1
    return count, digest.hexdigest()


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------
def run_pipeline(db, source_name=SOURCE_COLLECTION, target_name=TARGET_COLLECTION,
                 limit=None, rebuild=False, dry_run=False, batch_size=1000):
    """
    Process api_jobs documents and upsert them into `target_name`.
    Returns a stats dict (also used by the tests and the summary printer).
    """
    # ---- safety guards ----------------------------------------------------
    if target_name == source_name or target_name == SOURCE_COLLECTION:
        raise ValueError("Refusing to write into the original api_jobs collection.")
    if not target_name.startswith("ml_"):
        raise ValueError("Target collection name must start with 'ml_' for safety.")

    source = db[source_name]
    target = db[target_name]

    stats = {
        "total_source": 0,
        "removed_empty": 0,
        "removed_too_short": 0,
        "valid_records": 0,           # usable after cleaning (before de-duplication)
        "removed_duplicates": 0,
        "processed": 0,               # unique, usable records
        "docs_with_skills": 0,
        "total_skill_mentions": 0,
        "docs_with_listed_skills": 0,
        "docs_with_category": 0,
        "skill_counter": Counter(),
        "category_counter": Counter(),
        "job_type_counter": Counter(),
        "db_inserted": 0,
        "db_updated": 0,
        "db_unchanged": 0,
        "dry_run": dry_run,
        "target_name": target_name,
        "target_total_after": None,
    }

    if rebuild and not dry_run:
        target.delete_many({})        # only the derived ml_* collection

    if not dry_run:
        target.create_index("source_id", unique=True)
        target.create_index("extracted_skills")
        target.create_index("category")

    cursor = source.find({}, SOURCE_PROJECTION).sort("_id", 1)   # stable order
    if limit:
        cursor = cursor.limit(limit)

    seen_keys = set()
    operations = []
    now = datetime.now(timezone.utc)

    def flush():
        if not operations:
            return
        result = target.bulk_write(operations, ordered=False)
        stats["db_inserted"] += result.upserted_count
        stats["db_updated"] += result.modified_count
        stats["db_unchanged"] += result.matched_count - result.modified_count
        operations.clear()

    for doc in cursor:
        stats["total_source"] += 1
        result = preprocess_job(doc)

        if result.status == "empty":
            stats["removed_empty"] += 1
            continue
        if result.status == "too_short":
            stats["removed_too_short"] += 1
            continue

        stats["valid_records"] += 1
        if result.dedupe_key in seen_keys:        # first occurrence (lowest _id) wins
            stats["removed_duplicates"] += 1
            continue
        seen_keys.add(result.dedupe_key)

        record = result.record
        stats["processed"] += 1
        stats["total_skill_mentions"] += record["skill_count"]
        if record["skill_count"]:
            stats["docs_with_skills"] += 1
            stats["skill_counter"].update(record["extracted_skills"])
        if record["listed_skills"]:
            stats["docs_with_listed_skills"] += 1
        if record["category"]:
            stats["docs_with_category"] += 1
            stats["category_counter"][record["category"]] += 1
        stats["job_type_counter"][record["job_type"] or "UNSPECIFIED"] += 1

        if not dry_run:
            fields = {k: v for k, v in record.items() if k != "source_id"}
            operations.append(UpdateOne(
                {"source_id": record["source_id"]},
                {"$set": fields, "$setOnInsert": {"created_at": now}},
                upsert=True,
            ))
            if len(operations) >= batch_size:
                flush()

    if not dry_run:
        flush()
        stats["target_total_after"] = target.count_documents({})
    return stats


# ---------------------------------------------------------------------------
# Pretty summary
# ---------------------------------------------------------------------------
def print_summary(stats, top_n=15):
    total = stats["total_source"]
    processed = stats["processed"]
    pct = lambda part, whole: f"{(100.0 * part / whole):.1f}%" if whole else "n/a"

    print("\n" + "=" * 62)
    print("PHASE 7 - PREPROCESSING SUMMARY" + ("  (DRY RUN - nothing written)" if stats["dry_run"] else ""))
    print("=" * 62)
    print(f"Total source records read ........ {total}")
    print(f"Valid records (usable text) ...... {stats['valid_records']}")
    print(f"Removed records .................. {stats['removed_empty'] + stats['removed_too_short'] + stats['removed_duplicates']}")
    print(f"   - empty (no title/description)  {stats['removed_empty']}")
    print(f"   - too short (< 3 tokens) ...... {stats['removed_too_short']}")
    print(f"   - duplicates (same title+text)  {stats['removed_duplicates']}")
    print(f"Successfully processed ........... {processed}")

    print("\nExtracted skills (dictionary-based, from title + description text)")
    print(f"   jobs with >= 1 extracted skill  {stats['docs_with_skills']} ({pct(stats['docs_with_skills'], processed)})")
    avg = stats["total_skill_mentions"] / processed if processed else 0
    print(f"   average skills per job ........ {avg:.2f}")
    print(f"   distinct skills found ......... {len(stats['skill_counter'])}")
    print(f"   top {top_n}: " + ", ".join(f"{k} ({v})" for k, v in stats["skill_counter"].most_common(top_n)))

    print("\nFrom the posting's own text (kept in separate fields)")
    print(f"   jobs with a 'Category:' label . {stats['docs_with_category']} ({pct(stats['docs_with_category'], processed)})")
    print(f"   distinct categories ........... {len(stats['category_counter'])}")
    print(f"   jobs with a listed 'Skills:' .. {stats['docs_with_listed_skills']} ({pct(stats['docs_with_listed_skills'], processed)})")
    print("   job types: " + ", ".join(f"{k}={v}" for k, v in sorted(stats["job_type_counter"].items())))

    print(f"\nMongoDB -> collection '{stats['target_name']}'")
    if stats["dry_run"]:
        print("   (dry run: no database writes)")
    else:
        print(f"   inserted (new) ................ {stats['db_inserted']}")
        print(f"   updated (changed) ............. {stats['db_updated']}")
        print(f"   unchanged (already up to date)  {stats['db_unchanged']}")
        print(f"   documents now in collection ... {stats['target_total_after']}")
    print("=" * 62)


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase 7: preprocess api_jobs into ml_processed_jobs")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N api_jobs documents")
    parser.add_argument("--dry-run", action="store_true", help="compute everything but write nothing")
    parser.add_argument("--rebuild", action="store_true", help="empty ml_processed_jobs first (api_jobs is never touched)")
    parser.add_argument("--skip-integrity-check", action="store_true", help="skip the before/after api_jobs fingerprint")
    args = parser.parse_args()

    from utils.db import get_db, test_connection

    print("Connecting to MongoDB...")
    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()
    print(f"MongoDB connection successful.\nDatabase: {db.name}")

    source_count = db[SOURCE_COLLECTION].count_documents({})
    print(f"\napi_jobs documents: {source_count}", end="")
    print("  (matches the expected 53,058)" if source_count == EXPECTED_SOURCE_COUNT
          else f"  (WARNING: expected {EXPECTED_SOURCE_COUNT})")
    if source_count == 0:
        print("api_jobs is empty - import the dataset first (utils/import_dataset.py). Nothing to do.")
        sys.exit(1)

    before = None
    if not args.skip_integrity_check:
        print("Computing api_jobs fingerprint BEFORE processing (read-only)...")
        before = fingerprint_collection(db[SOURCE_COLLECTION])

    print("\nProcessing..." + (" (dry run)" if args.dry_run else ""))
    stats = run_pipeline(db, limit=args.limit, rebuild=args.rebuild, dry_run=args.dry_run)
    print_summary(stats)

    if not args.dry_run and args.limit is None and stats["target_total_after"] != stats["processed"]:
        print(f"\nNOTE: ml_processed_jobs holds {stats['target_total_after']} documents but this run produced "
              f"{stats['processed']}. Older entries are left over from an earlier run; "
              "run again with --rebuild for a clean collection.")

    if before is not None:
        print("\nVerifying api_jobs was not modified (read-only)...")
        after = fingerprint_collection(db[SOURCE_COLLECTION])
        if after == before:
            print(f"api_jobs unchanged: {after[0]} documents, fingerprint identical "
                  f"({after[1][:16]}...).")
        else:
            print("!!! api_jobs fingerprint CHANGED - stop and investigate. "
                  f"before={before[0]} docs, after={after[0]} docs")
            sys.exit(2)


if __name__ == "__main__":
    main()
