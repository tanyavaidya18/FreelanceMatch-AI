"""
WSGI entry point for production servers (gunicorn on Render):

    gunicorn -c gunicorn.conf.py wsgi:app

`app.py` builds the Flask app at import time and validates the environment (SECRET_KEY, MONGO_URI),
so a bad production configuration stops the deploy instead of serving requests with unsafe settings.
Nothing here connects to MongoDB; the first request does.
"""

from app import app  # noqa: F401  (gunicorn looks up `app` in this module)
