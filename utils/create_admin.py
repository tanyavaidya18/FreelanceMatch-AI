"""
Create the (single) admin account for FreelanceMatch.
Reads credentials from environment variables. Never hard-coded, never printed.
Safe to run more than once - won't create a duplicate.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone
from dotenv import load_dotenv

from utils.db import get_db, test_connection
from utils.security import hash_password, normalize_email, is_valid_email, is_strong_password

load_dotenv()


def create_admin():
    name = os.environ.get("ADMIN_NAME", "").strip()
    email = normalize_email(os.environ.get("ADMIN_EMAIL", ""))
    password = os.environ.get("ADMIN_PASSWORD", "")

    if not name:
        print("ERROR: ADMIN_NAME is not set in .env")
        return False
    if not email or not is_valid_email(email):
        print("ERROR: ADMIN_EMAIL is missing or not a valid email address.")
        return False
    if not password:
        print("ERROR: ADMIN_PASSWORD is not set in .env")
        return False
    strong, message = is_strong_password(password)
    if not strong:
        print(f"ERROR: ADMIN_PASSWORD is too weak - {message}")
        return False

    print("Connecting to MongoDB...")
    success, message = test_connection(verbose=False)
    if not success:
        print(message)
        return False
    print("MongoDB connection successful.\n")

    db = get_db()
    existing = db.users.find_one({"email": email})
    if existing:
        if existing.get("role") == "ADMIN":
            print(f"Admin account already exists for {email} - nothing to do.")
        else:
            print(f"A non-admin account already exists for {email}. Choose a different ADMIN_EMAIL.")
        return False

    now = datetime.now(timezone.utc)
    db.users.insert_one({
        "name": name, "email": email,
        "password_hash": hash_password(password),
        "role": "ADMIN", "created_at": now, "updated_at": now,
    })
    print(f"Admin account created successfully for {email}.")
    return True


if __name__ == "__main__":
    create_admin()
