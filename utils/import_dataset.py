"""
Dataset import utility for FreelanceMatch — imports dataset/upwork-jobs.csv
into the api_jobs collection. Real data only, no fabrication. Uses `link`
as a natural unique key so re-running never creates duplicates.
"""

import sys
import os
from datetime import datetime, timezone

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from utils.db import get_db, test_connection

CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset", "upwork-jobs.csv",
)
BATCH_SIZE = 1000


def read_dataset(csv_path=CSV_PATH):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}.")
    return pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)


def row_to_document(row):
    def clean(value):
        if pd.isna(value):
            return None
        return value

    return {
        "external_id": clean(row.get("link")),
        "title": clean(row.get("title")),
        "description": clean(row.get("description")),
        "category": None,
        "skills": None,
        "location": clean(row.get("country")),
        "budget": clean(row.get("budget")),
        "is_hourly": clean(row.get("is_hourly")),
        "hourly_low": clean(row.get("hourly_low")),
        "hourly_high": clean(row.get("hourly_high")),
        "source": "Upwork",
        "source_url": clean(row.get("link")),
        "published_date": clean(row.get("published_date")),
        "created_at": datetime.now(timezone.utc),
    }


def import_dataset():
    print("Connecting to MongoDB...")
    success, message = test_connection(verbose=False)
    if not success:
        print(message)
        return

    db = get_db()
    print("MongoDB connection successful.")
    print(f"Database: {db.name}\n")

    print("Reading dataset...")
    df = read_dataset()
    total_rows = len(df)
    print(f"Rows found: {total_rows}\n")

    collection = db["api_jobs"]
    collection.create_index("external_id", unique=True)

    inserted = 0
    duplicates_skipped = 0
    errors = 0
    batch = []

    def flush_batch(batch):
        nonlocal inserted, duplicates_skipped, errors
        if not batch:
            return
        try:
            result = collection.insert_many(batch, ordered=False)
            inserted += len(result.inserted_ids)
        except Exception as exc:
            write_errors = getattr(exc, "details", {}).get("writeErrors", [])
            duplicate_count = sum(1 for e in write_errors if e.get("code") == 11000)
            other_errors = len(write_errors) - duplicate_count
            attempted = len(batch)
            inserted += attempted - len(write_errors)
            duplicates_skipped += duplicate_count
            errors += other_errors

    print("Importing into 'api_jobs'...")
    for _, row in df.iterrows():
        batch.append(row_to_document(row))
        if len(batch) >= BATCH_SIZE:
            flush_batch(batch)
            batch = []
    flush_batch(batch)

    print("\nImport completed.")
    print(f"Documents inserted: {inserted}")
    print(f"Duplicates skipped: {duplicates_skipped}")
    if errors:
        print(f"Other errors: {errors}")

    return {"total_rows": total_rows, "inserted": inserted,
            "duplicates_skipped": duplicates_skipped, "errors": errors}


if __name__ == "__main__":
    import_dataset()
