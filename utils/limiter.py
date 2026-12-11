"""
Generic in-memory sliding-window rate limiter (Phase 24).

    @rate_limit("chat", 30, 60)          # 30 requests per 60 seconds per user (or IP when signed out)
    def chat(): ...

Like utils/rate_limit.py (the login throttle) the counters live in one process, so with several gunicorn
workers each counts separately; the provided configuration uses one worker. Exceeding the limit returns
HTTP 429 (JSON for requests that accept JSON, otherwise a plain page).
"""

import threading
import time
from collections import defaultdict, deque
from functools import wraps

from flask import jsonify, request, session

_lock = threading.Lock()
_hits = defaultdict(deque)
_MAX_KEYS = 20000


def allow(key, limit, window_seconds, now=None):
    """True when the call is allowed (and records it); False when the limit is reached."""
    now = time.time() if now is None else now
    with _lock:
        if len(_hits) > _MAX_KEYS:
            _hits.clear()
        queue = _hits[key]
        while queue and now - queue[0] > window_seconds:
            queue.popleft()
        if len(queue) >= limit:
            return False
        queue.append(now)
        return True


def reset_all():
    with _lock:
        _hits.clear()


def rate_limit(name, limit, window_seconds):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            who = session.get("user_id") or request.remote_addr or "anon"
            if not allow(f"{name}|{who}", limit, window_seconds):
                if request.accept_mimetypes.best == "application/json" or request.is_json:
                    return jsonify(ok=False, error="Too many requests. Please slow down and try again shortly."), 429
                return ("Too many requests. Please slow down and try again shortly.", 429)
            return view(*args, **kwargs)
        return wrapped
    return decorator
