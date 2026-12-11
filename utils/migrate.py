"""
Safe, idempotent database migration for Phases 15-24.

    python utils/migrate.py            # apply
    python utils/migrate.py --dry-run  # show what would be done, change nothing

What it does (and ONLY this):
  * creates the new collections (resumes, messages, ... see models/schemas.NEW_COLLECTION_NAMES) when missing,
    with a JSON-schema validator at validationLevel "moderate" (existing rows are never rejected);
  * widens the `projects` status validator so UNDER_REVIEW / COMPLETED / CANCELLED are accepted;
  * creates the indexes in models/schemas.NEW_INDEXES (create_index is a no-op when it already exists).
What it NEVER does: drop a collection or index, delete or rewrite a document, touch `api_jobs` documents
(no data is read from or written to them), or create users. Running it twice changes nothing the second time.
Existing users without `email_verified` are treated as verified by the code, so no back-fill is needed.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymongo.errors import CollectionInvalid, OperationFailure, PyMongoError

from models.schemas import NEW_COLLECTION_NAMES, NEW_INDEXES, NEW_VALIDATORS, PROJECTS_VALIDATOR
from utils.db import get_db, test_connection


def migrate(db=None, dry_run=False, out=print):
    """Apply the migration to `db` (default: the configured database). Returns a summary dict."""
    db = db if db is not None else get_db()
    summary = {"collections_created": [], "indexes_ensured": [], "indexes_skipped": [], "validators_updated": []}
    existing = set(db.list_collection_names())

    for name in NEW_COLLECTION_NAMES:
        if name in existing:
            out(f"  - {name}: exists")
            continue
        out(f"  - {name}: {'would create' if dry_run else 'created'}")
        summary["collections_created"].append(name)
        if dry_run:
            continue
        try:
            db.create_collection(name, validator=NEW_VALIDATORS[name], validationLevel="moderate") \
                if name in NEW_VALIDATORS else db.create_collection(name)
        except CollectionInvalid:
            pass

    # projects: accept the Phase 22 statuses (collMod only edits the validator; it never touches documents).
    if "projects" in existing and not dry_run:
        try:
            db.command("collMod", "projects", validator=PROJECTS_VALIDATOR, validationLevel="moderate")
            summary["validators_updated"].append("projects")
            out("  - projects: status validator widened")
        except PyMongoError as exc:
            out(f"  - projects: validator update skipped ({exc})")

    for collection, keys, options in NEW_INDEXES:
        label = options.get("name", str(keys))
        if dry_run:
            out(f"  - {collection}.{label}: would ensure")
            continue
        try:
            db[collection].create_index(keys, **options)
            summary["indexes_ensured"].append(f"{collection}.{label}")
        except OperationFailure as exc:         # e.g. an equivalent index already exists under another name
            summary["indexes_skipped"].append(f"{collection}.{label}: {exc}")
            out(f"  - {collection}.{label}: skipped ({exc})")
    out(f"Indexes ensured: {len(summary['indexes_ensured'])}, skipped: {len(summary['indexes_skipped'])}")
    return summary


def main():
    dry = "--dry-run" in sys.argv
    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()
    print(f"Database: {db.name}   mode: {'DRY RUN' if dry else 'APPLY'}")
    migrate(db, dry_run=dry)
    print("Migration complete." if not dry else "Dry run complete; nothing was changed.")


if __name__ == "__main__":
    main()
