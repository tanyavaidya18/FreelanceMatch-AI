"""
MongoDB connection layer for FreelanceMatch.
"""

import os
import re

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from config import Config

_client = None
_override_db = None            # tests may point the whole app at one database object (see set_db_override)


def redact_uri(uri):
    """Hide the user:password part of a MongoDB URI so credentials never reach logs or the console."""
    return re.sub(r"(://)[^@/]+@", r"\1***:***@", uri or "")


def _patch_mongomock(mongomock):
    """mongomock cannot create collections with a JSON-schema validator; accept and ignore the option.
    (So $jsonSchema validators are NOT exercised by the mongomock-based tests; see docs/TESTING.)"""
    if getattr(mongomock.database.Database, "_fm_patched", False):
        return
    original = mongomock.database.Database.create_collection

    def create_collection(self, name, **kwargs):
        for option in ("validator", "validationLevel", "validationAction"):
            kwargs.pop(option, None)
        return original(self, name, **kwargs)

    original_command = mongomock.database.Database.command

    def command(self, command, *args, **kwargs):
        if command == "collMod":            # validator updates are not supported by mongomock: no-op
            return {"ok": 1.0}
        return original_command(self, command, *args, **kwargs)

    mongomock.database.Database.create_collection = create_collection
    mongomock.database.Database.command = command
    mongomock.database.Database._fm_patched = True


def set_db_override(db):
    """TESTS ONLY: make get_db() return `db` (e.g. a mongomock database). Pass None to undo."""
    global _override_db
    _override_db = db


def get_client():
    global _client
    if _client is None and os.environ.get("FM_DB_BACKEND", "").lower() == "mongomock":
        # Used by the automated tests only: an in-memory fake MongoDB, so nothing touches a real database.
        import mongomock
        _patch_mongomock(mongomock)
        _client = mongomock.MongoClient()
        return _client
    if _client is None:
        # Atlas (mongodb+srv://) needs a little longer than localhost to answer the first request after a cold start.
        _client = MongoClient(
            Config.MONGO_URI,
            serverSelectionTimeoutMS=10000 if Config.PRODUCTION else 4000,
            maxPoolSize=int(os.environ.get("MONGO_MAX_POOL", "20")),
            appname="freelancematch",
        )
    return _client


def get_db():
    if _override_db is not None:
        return _override_db
    client = get_client()
    return client[Config.MONGO_DB_NAME]


def test_connection(verbose=True):
    try:
        client = get_client()
        client.admin.command("ping")
        db_name = Config.MONGO_DB_NAME
        if verbose:
            print("MongoDB connection successful.")
            print(f"Database: {db_name}")
        return True, f"Connected to MongoDB database '{db_name}'."
    except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
        message = (
            "MongoDB connection FAILED.\n"
            f"Tried URI: {redact_uri(Config.MONGO_URI)}\n"
            "Make sure MongoDB is installed and running locally.\n"
            f"Underlying error: {exc}"
        )
        if verbose:
            print(message)
        return False, message
