"""
Read-only check: confirms api_jobs document count matches the CSV row
count. Never inserts, deletes, or modifies anything.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.db import get_db, test_connection
from utils.import_dataset import read_dataset, CSV_PATH


def verify():
    print("Connecting to MongoDB...")
    success, message = test_connection(verbose=False)
    if not success:
        print(message)
        return None
    print("MongoDB connection successful.\n")

    db = get_db()
    db_count = db.api_jobs.count_documents({})
    df = read_dataset(CSV_PATH)
    csv_count = len(df)

    print(f"CSV rows (dataset/upwork-jobs.csv): {csv_count}")
    print(f"Documents in api_jobs collection:   {db_count}")

    if db_count == csv_count:
        print("\nOK - api_jobs document count matches the dataset. No re-import needed.")
    else:
        print("\nMISMATCH - do not re-import automatically. Investigate first.")

    return {"csv_count": csv_count, "db_count": db_count, "match": db_count == csv_count}


if __name__ == "__main__":
    verify()
