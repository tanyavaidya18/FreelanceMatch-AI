"""
Tiny in-memory login throttle (Phase 14).

Counts FAILED sign-ins per (client address + email) inside a sliding window. After
LOGIN_MAX_FAILURES failures the pair is blocked until the oldest failure leaves the window.
A successful sign-in clears the counter.

Limits to know about (also in the README): the counters live in the memory of one process, so
with several gunicorn workers each worker counts separately, and a restart clears them. The
provided gunicorn config uses a single worker for that reason. It slows down password guessing;
it is not a substitute for a WAF.
"""

import threading
import time
from collections import defaultdict, deque

_lock = threading.Lock()
_failures = defaultdict(deque)          # key -> timestamps of recent failures
_MAX_KEYS = 10_000                      # bound memory if someone sprays many emails


def _key(address, email):
    return f"{address}|{(email or '').strip().lower()[:254]}"


def _prune(queue, window_seconds, now):
    while queue and now - queue[0] > window_seconds:
        queue.popleft()


def is_blocked(address, email, max_failures, window_minutes, now=None):
    """Returns (blocked, seconds_until_unblocked)."""
    now = time.time() if now is None else now
    window = window_minutes * 60
    with _lock:
        queue = _failures.get(_key(address, email))
        if not queue:
            return False, 0
        _prune(queue, window, now)
        if len(queue) >= max_failures:
            return True, max(1, int(window - (now - queue[0])))
        return False, 0


def record_failure(address, email, now=None):
    now = time.time() if now is None else now
    with _lock:
        if len(_failures) >= _MAX_KEYS:
            _failures.clear()           # crude but safe cap
        _failures[_key(address, email)].append(now)


def clear(address, email):
    with _lock:
        _failures.pop(_key(address, email), None)


def reset_all():
    with _lock:
        _failures.clear()
