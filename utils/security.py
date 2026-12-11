"""
Security helpers for FreelanceMatch authentication.
"""

import re
from werkzeug.security import generate_password_hash, check_password_hash

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VALID_ROLES = ("CLIENT", "FREELANCER")
MAX_PASSWORD_LENGTH = 128
MAX_NAME_LENGTH = 100
MAX_EMAIL_LENGTH = 254


def hash_password(plain_password: str) -> str:
    return generate_password_hash(plain_password)


def verify_password(password_hash: str, plain_password: str) -> bool:
    return check_password_hash(password_hash, plain_password)


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def is_valid_email(email: str) -> bool:
    return bool(EMAIL_REGEX.match(email or ""))


def is_strong_password(password: str):
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if len(password) > MAX_PASSWORD_LENGTH:          # Phase 14: do not hash megabyte-sized "passwords"
        return False, f"Password must be at most {MAX_PASSWORD_LENGTH} characters long."
    if not re.search(r"[A-Za-z]", password):
        return False, "Password must contain at least one letter."
    if not re.search(r"[0-9]", password):
        return False, "Password must contain at least one number."
    return True, ""


def validate_registration_input(name, email, password, confirm_password, role):
    errors = []

    if not name or not name.strip():
        errors.append("Full name is required.")
    elif len(name.strip()) > MAX_NAME_LENGTH:
        errors.append(f"Full name must be at most {MAX_NAME_LENGTH} characters.")

    email = normalize_email(email)
    if not email:
        errors.append("Email is required.")
    elif len(email) > MAX_EMAIL_LENGTH or not is_valid_email(email):
        errors.append("Please enter a valid email address.")

    if not password:
        errors.append("Password is required.")
    else:
        strong, message = is_strong_password(password)
        if not strong:
            errors.append(message)

    if password != confirm_password:
        errors.append("Passwords do not match.")

    if role not in VALID_ROLES:
        errors.append("Please choose a valid account type.")

    return errors
