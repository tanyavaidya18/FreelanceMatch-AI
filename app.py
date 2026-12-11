"""
FreelanceMatch - Application Entry Point

Phase 1: Basic Flask app + landing page.
Phase 2: MongoDB connection.
Phase 3: Authentication (register/login/logout) + role-based dashboards.
Phase 4: Freelancer profile module.
Phase 5: Client profile + full project CRUD module.
Phase 6: Search & filtering for projects, freelancers, and real Upwork jobs.
Phase 12: Application & hiring workflow (routes/applications.py).
Phases 15-24: AI resume analyzer, semantic recommendations, chatbot, skill gap, writing assistant, messaging,
profiles/reviews, project workspace, budget prediction / fraud screening, security, admin analytics, premium UI.
Each feature lives in its own blueprint module listed in FEATURE_BLUEPRINTS below.
"""

import importlib
import logging
import os
import time

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from config import Config, validate_config
from utils.csrf import init_csrf
from utils.db import test_connection
from extensions import init_realtime, socketio
from utils.navigation import init_navigation
from utils.uploads import apply_upload_limit

from routes.auth import auth_bp
from routes.client import client_bp
from routes.freelancer import freelancer_bp
from routes.admin import admin_bp
from routes.projects import projects_bp
from routes.freelancers import freelancers_bp
from routes.jobs import jobs_bp
from routes.applications import applications_bp


# (module, blueprint attribute). Registered in this order. A module that does not exist is logged and skipped so a
# feature can be removed without breaking the rest; tests/test_integration.py asserts that none is missing.
FEATURE_BLUEPRINTS = [
    ("routes.files", "files_bp"),
    ("routes.auth_extra", "auth_extra_bp"),       # Phase 24: email verification, OTP, password reset, Google OAuth
    ("routes.account", "account_bp"),             # Phase 24: privacy, account deletion, blocking, reporting
    ("routes.resume", "resume_bp"),               # Phase 15
    ("routes.recommend_ai", "recommend_bp"),      # Phase 16
    ("routes.chatbot", "chatbot_bp"),             # Phase 17
    ("routes.skillgap", "skillgap_bp"),           # Phase 18
    ("routes.assistant", "assistant_bp"),         # Phase 19
    ("routes.messaging", "messaging_bp"),         # Phase 20
    ("routes.notifications", "notifications_bp"), # Phase 20
    ("routes.portfolio", "portfolio_bp"),         # Phase 21
    ("routes.reviews", "reviews_bp"),             # Phase 21
    ("routes.workspace", "workspace_bp"),         # Phase 22
    ("routes.budget", "budget_bp"),               # Phase 23A
    ("routes.admin_ai", "admin_ai_bp"),           # Phase 23B / 24C: moderation, reports, audit, exports
]


def register_feature_blueprints(app):
    for module_name, attribute in FEATURE_BLUEPRINTS:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise                                       # a real missing dependency inside the module: fail loudly
            app.logger.warning("Feature module %s is not installed; skipped.", module_name)
            continue
        app.register_blueprint(getattr(module, attribute))


# Scripts/styles/fonts come from self + the CDNs the templates use. 'unsafe-inline' is still needed because the
# pages embed small inline scripts for chart data (documented in docs/SECURITY.md as a known limitation).
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com data:; "
    "img-src 'self' data: blob: https://*.googleusercontent.com; "
    "connect-src 'self' ws: wss:; frame-ancestors 'self'; base-uri 'self'; form-action 'self'"
)


def create_app():
    validate_config(Config)                    # Phase 14: refuse to start with unsafe production settings
    app = Flask(__name__)
    app.config.from_object(Config)

    if app.config["TRUST_PROXY"]:              # behind Render's proxy: honour X-Forwarded-Proto / -For
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app.register_blueprint(auth_bp)
    app.register_blueprint(client_bp)
    app.register_blueprint(freelancer_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(projects_bp)
    app.register_blueprint(freelancers_bp)
    app.register_blueprint(jobs_bp)
    app.register_blueprint(applications_bp)    # Phase 12
    register_feature_blueprints(app)           # Phases 15-24

    apply_upload_limit(app)                    # must run BEFORE the CSRF hook (which reads the form body)
    init_csrf(app)                             # Phase 14: token check on every POST
    init_navigation(app)                       # Phase 24: role-aware sidebar
    init_realtime(app)                         # Phase 20: Socket.IO

    @app.before_request
    def enforce_account_status():
        """A signed-in user whose account was suspended/deleted is signed out (checked at most once a minute)."""
        if "user_id" not in session or request.path.startswith("/static/"):
            return None
        now = time.time()
        if now - session.get("_status_checked", 0) < 60:
            return None
        from utils.common import to_oid
        from utils.db import get_db
        try:
            user = get_db().users.find_one({"_id": to_oid(session["user_id"])}, {"status": 1})
        except Exception:
            return None                                     # database hiccup: do not lock everyone out
        if user is None or user.get("status") in ("SUSPENDED", "DELETED"):
            session.clear()
            return redirect(url_for("auth.login"))
        session["_status_checked"] = now
        return None

    @app.route("/")
    def home():
        from services.platform_stats import public_counts
        return render_template("index.html", counts=public_counts())

    @app.route("/healthz")
    def healthz():
        """Render health check. Shallow by default (never touches the database);
        /healthz?deep=1 also pings MongoDB and returns 503 if it is unreachable."""
        if request.args.get("deep"):
            connected, _ = test_connection(verbose=False)
            if not connected:
                return jsonify(status="degraded", database="unreachable"), 503
            return jsonify(status="ok", database="ok")
        return jsonify(status="ok")

    @app.context_processor
    def asset_helpers():
        """{{ asset_v('css/style.css') }} -> file mtime, so browsers cache static files but pick up changes."""
        def asset_v(filename):
            try:
                return int(os.path.getmtime(os.path.join(app.static_folder, filename)))
            except OSError:
                return 0
        return {"asset_v": asset_v}

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if app.config["PRODUCTION"]:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        # Signed-in pages must not be cached: after logout the Back button must not show private data.
        if "user_id" in session and not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(400)
    def bad_request(error):
        csrf = getattr(error, "description", "") == "csrf"
        return render_template("400.html", csrf=csrf), 400

    @app.errorhandler(403)
    def forbidden(_error):
        return render_template("403.html"), 403

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("404.html"), 404

    @app.errorhandler(413)
    def too_large(_error):
        if request.accept_mimetypes.best == "application/json" or request.path.startswith(("/chatbot", "/assistant")):
            return jsonify(ok=False, error="That upload is too large."), 413
        return render_template("400.html", csrf=False), 413

    @app.errorhandler(429)
    def too_many(_error):
        return jsonify(ok=False, error="Too many requests. Please slow down."), 429

    @app.errorhandler(500)
    def server_error(error):
        # Never show a traceback or database details to the user; the cause is in the server log.
        app.logger.exception("Unhandled error on %s: %s", request.path, error)
        return render_template("500.html"), 500

    return app


app = create_app()

if __name__ == "__main__":
    print("Checking MongoDB connection...")
    connected, _ = test_connection()
    if not connected:
        print(
            "\nWARNING: Continuing to start the Flask app without a "
            "working MongoDB connection.\n"
            "The landing page will still work, but registration, login, "
            "dashboards, profiles, projects, and search all require "
            "MongoDB to be running.\n"
        )
    socketio.run(app, debug=app.config["DEBUG"], allow_unsafe_werkzeug=True)
