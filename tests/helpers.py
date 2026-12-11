"""
Shared test helpers for the Phase 15-24 tests.

SAFETY: importing this module sets FM_DB_BACKEND=mongomock BEFORE the app is imported, so every database call in
the tests goes to an in-memory fake MongoDB. No test can reach (let alone change) a real database.
Each test class should call fresh_db() in setUp/setUpClass to get an empty database.

Typical use:
    from tests.helpers import make_client, register, login, post_form, fresh_db
"""

import os
import re
import sys

os.environ["FM_DB_BACKEND"] = "mongomock"
os.environ.setdefault("APP_ENV", "development")
os.environ.pop("RENDER", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mongomock                                   # noqa: E402

import utils.db as dbm                             # noqa: E402
from utils import limiter, rate_limit              # noqa: E402

PASSWORD = "Passw0rd!x"


def fresh_db(name="fm_test"):
    """Brand-new empty in-memory database wired into the whole app; also clears in-process throttles."""
    client = mongomock.MongoClient()
    db = client[name]
    dbm.set_db_override(db)
    limiter.reset_all()
    rate_limit.reset_all()
    return db


def get_app():
    import app as app_module
    app_module.app.config["TESTING"] = True
    return app_module.app


def make_client(csrf=True):
    """Flask test client. csrf=False switches the CSRF check off (only for tests that are not about CSRF)."""
    app = get_app()
    app.config["CSRF_ENABLED"] = bool(csrf)
    return app.test_client()


def csrf_token(client):
    """Fetch a CSRF token the same way a browser does: from the <meta name="csrf-token"> of a normal page."""
    html = client.get("/login").get_data(as_text=True)
    match = re.search(r'name="csrf-token" content="([^"]+)"', html)
    return match.group(1) if match else ""


def post_form(client, url, data=None, **kwargs):
    data = dict(data or {})
    if client.application.config.get("CSRF_ENABLED", True):
        data.setdefault("csrf_token", csrf_token(client))
    return client.post(url, data=data, **kwargs)


def post_json(client, url, payload=None, **kwargs):
    headers = dict(kwargs.pop("headers", {}))
    if client.application.config.get("CSRF_ENABLED", True):
        headers.setdefault("X-CSRF-Token", csrf_token(client))
    return client.post(url, json=payload or {}, headers=headers, **kwargs)


def register(name, email, role, password=PASSWORD, verified=True):
    """Create a user directly through the service layer (bypasses the web form). Returns the user id (str)."""
    from services.auth_service import register_user
    user_id = register_user(name, email, password, role)
    if verified:
        from bson import ObjectId
        dbm.get_db().users.update_one({"_id": ObjectId(user_id)}, {"$set": {"email_verified": True}})
    return user_id


def login(client, email, password=PASSWORD):
    return post_form(client, "/login", {"email": email, "password": password})


def logged_in_client(name, email, role, csrf=True):
    """(client, user_id) for a freshly registered, signed-in user."""
    user_id = register(name, email, role)
    client = make_client(csrf)
    response = login(client, email)
    assert response.status_code in (302, 303), f"login failed: {response.status_code}"
    return client, user_id


def create_admin(email="admin@example.com"):
    from datetime import datetime, timezone
    from utils.security import hash_password
    result = dbm.get_db().users.insert_one({"name": "Root Admin", "email": email, "role": "ADMIN",
                                            "password_hash": hash_password(PASSWORD), "email_verified": True,
                                            "created_at": datetime.now(timezone.utc)})
    return str(result.inserted_id)
