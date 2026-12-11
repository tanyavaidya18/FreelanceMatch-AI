"""
Configuration for FreelanceMatch.
Reads all secrets/settings from environment variables - nothing hard-coded.

Phase 14: production-safe defaults.
  * DEBUG is OFF unless FLASK_DEBUG=true (the old default was always on).
  * In production (APP_ENV=production, or running on Render) a real SECRET_KEY is REQUIRED: the app
    refuses to start with a missing or placeholder key instead of silently signing sessions with a
    publicly known one.
  * Session cookies are HttpOnly + SameSite=Lax, and Secure in production.
  * MONGO_URI may be a local URI or a MongoDB Atlas `mongodb+srv://` URI.
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()

_PLACEHOLDER_KEYS = {"", "dev-secret-key-change-me", "change-me", "changeme", "your-secret-key"}


def _flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def is_production():
    """True when APP_ENV=production or when running on Render (which sets RENDER=true)."""
    return os.environ.get("APP_ENV", "").strip().lower() == "production" or _flag("RENDER")


class ConfigError(RuntimeError):
    """Raised at start-up when a required production setting is missing."""


class Config:
    PRODUCTION = is_production()
    DEBUG = _flag("FLASK_DEBUG", False) and not PRODUCTION

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

    MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/freelance_match")
    MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "freelance_match")

    # --- sessions -----------------------------------------------------------
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = PRODUCTION                      # cookies only over HTTPS in production
    PERMANENT_SESSION_LIFETIME = int(os.environ.get("SESSION_HOURS", "8")) * 3600

    # --- CSRF (utils/csrf.py). Only switch off for automated tests of the older phases ---
    CSRF_ENABLED = _flag("CSRF_ENABLED", True)

    # --- login throttling (utils/rate_limit.py) ---
    LOGIN_MAX_FAILURES = int(os.environ.get("LOGIN_MAX_FAILURES", "5"))
    LOGIN_WINDOW_MINUTES = int(os.environ.get("LOGIN_WINDOW_MINUTES", "15"))

    # --- behind Render's proxy: trust X-Forwarded-* so HTTPS / client IP are right ---
    TRUST_PROXY = _flag("TRUST_PROXY", PRODUCTION)

    # Static files carry ?v=<mtime> (see asset_v in app.py), so they can be cached for a week in production.
    SEND_FILE_MAX_AGE_DEFAULT = timedelta(days=7) if PRODUCTION else None

    # --- uploads (Phase 15/20/21/22): private files live OUTSIDE static/, see utils/uploads.py ---
    UPLOAD_ROOT = os.environ.get("UPLOAD_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "instance", "uploads"))
    MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "5"))
    # Global body limit stays small. Only views decorated with @allow_uploads (utils/uploads.py) may receive a body up
    # to UPLOAD_MAX_CONTENT_LENGTH; everything else is still refused above 1 MB with HTTP 413.
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024
    UPLOAD_MAX_CONTENT_LENGTH = (MAX_UPLOAD_MB + 1) * 1024 * 1024
    JSON_SORT_KEYS = False

    # --- email (utils/emailer.py). Without SMTP_HOST, development prints mails to the log instead ---
    SMTP_HOST = os.environ.get("SMTP_HOST", "")
    SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
    SMTP_USERNAME = os.environ.get("SMTP_USERNAME", "")
    SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
    SMTP_USE_TLS = _flag("SMTP_USE_TLS", True)
    MAIL_FROM = os.environ.get("MAIL_FROM", "FreelanceMatch <no-reply@freelancematch.local>")
    # Email verification at sign-in. Default: required in production, optional in development.
    REQUIRE_EMAIL_VERIFICATION = _flag("REQUIRE_EMAIL_VERIFICATION", PRODUCTION)
    OTP_TTL_MINUTES = int(os.environ.get("OTP_TTL_MINUTES", "10"))

    # --- Google OAuth (routes/auth_extra.py). Disabled until both values are set ---
    GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
    GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")

    # --- AI provider (services/llm_service.py). "none" = local rule-based / template fallback only ---
    AI_PROVIDER = os.environ.get("AI_PROVIDER", "none").strip().lower()      # none | gemini | openai
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    AI_TIMEOUT_SECONDS = int(os.environ.get("AI_TIMEOUT_SECONDS", "20"))

    # --- semantic recommendations (ml/embeddings.py). Heavy features are opt-in ---
    SEMANTIC_ENABLED = _flag("SEMANTIC_ENABLED", True)                       # use embeddings when artifacts exist
    EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "auto")          # auto | sentence-transformers | lsa
    EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RECOMMENDATION_CACHE_TTL = int(os.environ.get("RECOMMENDATION_CACHE_TTL", "600"))   # seconds

    # --- currency. Dataset (Upwork) amounts are USD; platform project budgets are in DEFAULT_CURRENCY ---
    DEFAULT_CURRENCY = os.environ.get("DEFAULT_CURRENCY", "INR")
    USD_TO_INR = float(os.environ.get("USD_TO_INR", "83.0"))                 # approximate, configurable, never live

    # --- real-time messaging (Flask-SocketIO) ---
    SOCKETIO_ASYNC_MODE = os.environ.get("SOCKETIO_ASYNC_MODE", "threading")
    SOCKETIO_CORS_ORIGINS = os.environ.get("SOCKETIO_CORS_ORIGINS", "")      # comma list; empty = same origin only
    PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "")                  # used in emails / OAuth redirect


def validate_config(config=Config):
    """Fail fast on unsafe production settings. Called by create_app()."""
    if config.PRODUCTION:
        key = (config.SECRET_KEY or "").strip()
        if key.lower() in _PLACEHOLDER_KEYS or len(key) < 24:
            raise ConfigError(
                "SECRET_KEY must be set to a long random value in production "
                "(at least 24 characters). Generate one with: "
                "python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        if config.MONGO_URI.startswith("mongodb://localhost") or "127.0.0.1" in config.MONGO_URI:
            raise ConfigError("MONGO_URI points at a local MongoDB. Use your MongoDB Atlas connection string in production.")
        # Phase 24: fail closed. If verification is required but no mail server is configured, nobody could ever
        # verify and log in. Make the operator choose explicitly instead of silently skipping the check.
        if getattr(config, "REQUIRE_EMAIL_VERIFICATION", False) and not getattr(config, "SMTP_HOST", ""):
            raise ConfigError(
                "REQUIRE_EMAIL_VERIFICATION is on (the production default) but SMTP_HOST is not set, so verification "
                "emails cannot be sent. Configure SMTP_* or explicitly set REQUIRE_EMAIL_VERIFICATION=false."
            )
