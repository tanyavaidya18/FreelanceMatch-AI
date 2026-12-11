"""
Gunicorn settings for Render (used by:  gunicorn -c gunicorn.conf.py wsgi:app).

Why one worker with several threads (the defaults below)
  * The TF-IDF model is loaded into memory once per worker. One worker = one copy; that matters on a
    small instance.
  * The login throttle (utils/rate_limit.py) counts failures in process memory; with several workers
    each would count separately.
  * Requests spend most of their time waiting for MongoDB, which threads handle well.
Raise WEB_CONCURRENCY only on a larger instance, knowing the two points above.
"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"       # Render supplies PORT
workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
threads = int(os.environ.get("GUNICORN_THREADS", "16"))
worker_class = "gthread"
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))  # recommendation / evaluation pages can take a while
graceful_timeout = 30
keepalive = 5
max_requests = 1000                                       # recycle workers occasionally to cap memory growth
max_requests_jitter = 100
worker_tmp_dir = "/dev/shm"                               # heartbeat files in RAM (avoids slow disk on containers)
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
