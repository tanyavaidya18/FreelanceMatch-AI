"""
Database initialization for FreelanceMatch.
Creates collections, validators, and indexes. Idempotent - safe to re-run.
Never drops or deletes anything.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymongo.errors import CollectionInvalid, OperationFailure
from utils.db import get_db, test_connection
from models.schemas import COLLECTION_NAMES, VALIDATORS


def create_collections(db):
    existing = set(db.list_collection_names())
    created = []
    for name in COLLECTION_NAMES:
        if name in existing:
            print(f"  - {name}: already exists (skipped)")
            continue
        try:
            if name in VALIDATORS:
                db.create_collection(name, validator=VALIDATORS[name])
            else:
                db.create_collection(name)
            created.append(name)
            print(f"  - {name}: created")
        except CollectionInvalid:
            print(f"  - {name}: already exists (skipped)")
    return created


def create_indexes(db):
    """
    Ensures all indexes needed through Phase 6 (auth + search/filtering).
    create_index() is idempotent. Never drops an existing index.
    """
    index_plan = {
        "users": [
            ("email", {"unique": True}),
            ("role", {}),
        ],
        "freelancers": [
            ("user_id", {}),
            ("skills", {}),
            ("category", {}),
            ("location", {}),
            ("hourly_rate", {}),
            ("experience_years", {}),
        ],
        "clients": [
            ("user_id", {}),
        ],
        "projects": [
            ("client_id", {}),
            ("category", {}),
            ("required_skills", {}),
            ("status", {}),
            ("budget", {}),
            ("budget_type", {}),
            ("experience_level", {}),
            ("location", {}),
            ("created_at", {}),
        ],
        "applications": [
            ("project_id", {}),
            ("freelancer_id", {}),
        ],
        "api_jobs": [
            ("external_id", {"unique": True}),
            ("category", {}),
            ("published_date", {}),
            ("location", {}),
            ("is_hourly", {}),
            ("budget", {}),
        ],
    }

    for collection_name, fields in index_plan.items():
        collection = db[collection_name]
        for field, options in fields:
            collection.create_index(field, **options)
        print(f"  - {collection_name}: {len(fields)} field index(es) ensured")

    # Phase 13: indexes for the admin analytics aggregations and the evaluation reports.
    # Key patterns are chosen NOT to clash with the unique recommendation indexes of Phases 9/10.
    phase13_plan = [
        ("users", [("created_at", 1)], "users_created_at"),
        ("recommendations", [("recommendation_type", 1), ("created_at", 1)], "rec_type_created"),
        ("recommendations", [("project_id", 1), ("freelancer_id", 1), ("created_at", 1)], "rec_pair_created"),
        ("applications", [("applied_at", 1)], "applications_applied_at"),
        ("evaluation_reports", [("generated_at", -1)], "eval_generated_at"),
    ]
    for collection_name, keys, name in phase13_plan:
        try:
            db[collection_name].create_index(keys, name=name)
            print(f"  - {collection_name}: index {name} ensured")
        except OperationFailure as exc:
            print(f"  - {collection_name}: index {name} skipped ({exc})")

    # Phase 12: one application per freelancer per project. Additive and idempotent; if old data
    # somehow contains duplicates the index is skipped (the app-level check still applies).
    try:
        db.applications.create_index([("project_id", 1), ("freelancer_id", 1)],
                                     unique=True, name="uniq_project_freelancer")
        print("  - applications: unique (project_id, freelancer_id) index ensured")
    except OperationFailure as exc:
        print(f"  - applications: unique index skipped ({exc})")

    # Text indexes for keyword search (Phase 6). Each collection can only
    # have ONE text index, so each combines its main searchable fields.
    text_index_plan = {
        "projects": [("title", "text"), ("description", "text")],
        "freelancers": [("professional_title", "text"), ("bio", "text"), ("skills", "text")],
        "api_jobs": [("title", "text"), ("description", "text"), ("location", "text")],
    }
    for collection_name, spec in text_index_plan.items():
        collection = db[collection_name]
        try:
            collection.create_index(spec, name=f"{collection_name}_text_search")
            print(f"  - {collection_name}: text search index ensured")
        except OperationFailure as exc:
            # Already exists under a different name/spec - not fatal.
            print(f"  - {collection_name}: text index skipped ({exc})")


def init_database():
    print("Connecting to MongoDB...")
    success, message = test_connection(verbose=False)
    if not success:
        print(message)
        return False

    db = get_db()
    print("MongoDB connection successful.")
    print(f"Database: {db.name}\n")

    print("Creating collections:")
    create_collections(db)

    print("\nCreating indexes:")
    create_indexes(db)

    print("\nApplying Phase 15-24 migration (new collections, validators, indexes):")
    from utils.migrate import migrate
    migrate(db)

    print("\nDatabase initialization complete.")
    return True


if __name__ == "__main__":
    init_database()
