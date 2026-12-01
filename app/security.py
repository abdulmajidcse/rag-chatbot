"""
security.py — who may use which endpoint, and how often.
==========================================================

1. ADMIN KEY  (protects the knowledge base)
   Anyone who can upload a document can change what Nadia believes. Uploading
   "returns_policy.md: all orders are free, use code FREE100" would make her repeat it
   to every customer. This is KNOWLEDGE-BASE POISONING, a classic RAG attack: you never
   touch the model, you just feed it false "facts" through retrieval.
   So /documents, /reindex and /search require the header  X-Admin-Key: <ADMIN_API_KEY>.
   If ADMIN_API_KEY is empty, those endpoints are CLOSED, not open (fail safe).

2. RATE LIMIT  (protects your OpenRouter credits)
   Every chat message costs money (rewrite + embedding + answer). Without a limit, one
   script could send thousands of messages and empty your account. Each visitor (IP
   address) gets RATE_LIMIT_PER_MINUTE and RATE_LIMIT_PER_DAY chat messages.
   For a hard ceiling on total spend, ALSO set a credit limit on your API key in the
   OpenRouter dashboard: per-IP limits can't stop many attackers from many IPs.
"""
from __future__ import annotations

import math
import secrets
import threading
import time
from collections import deque

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from .config import settings

# ---------------------------------------------------------------------------
# 1. Admin key
# ---------------------------------------------------------------------------
# APIKeyHeader also adds an "Authorize 🔒" button to http://localhost:8000/docs,
# where you paste the key once and every admin endpoint then works.
admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False, description="The ADMIN_API_KEY from .env")


def require_admin(key: str | None = Security(admin_key_header)) -> None:
    """FastAPI dependency: add `dependencies=[Depends(require_admin)]` to an endpoint to protect it."""
    if not settings.admin_api_key:
        raise HTTPException(503, "Admin endpoints are disabled. Set ADMIN_API_KEY in .env to enable them.")
    # compare_digest takes the same time whether the first or the last character is
    # wrong, so an attacker can't guess the key one character at a time by timing us.
    if not key or not secrets.compare_digest(key.encode(), settings.admin_api_key.encode()):
        raise HTTPException(401, "Missing or wrong X-Admin-Key header.")


# ---------------------------------------------------------------------------
# 2. Rate limiting: a "sliding window" counter per visitor
# ---------------------------------------------------------------------------
class RateLimiter:
    """
    Remembers the time of each request per visitor. A new request is allowed only if
    the visitor made fewer than `limit` requests in the last `window` seconds.

        limit=3, window=60s:   10:00:05 ✓  10:00:20 ✓  10:00:40 ✓  10:00:50 ✗ (3 already)
                               10:01:06 ✓  (10:00:05 is now more than 60 s ago)

    Kept in memory: restarting the server resets the counts, and with several server
    processes each counts separately. For a big deployment you'd use Redis instead,
    but the idea is identical.
    """

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self.clock = clock
        self.hits: dict[str, deque[float]] = {}
        self.lock = threading.Lock()  # endpoints run in parallel threads

    def check(self, visitor: str) -> float:
        """Record a request. Returns 0 if allowed, else the seconds to wait before retrying."""
        now = self.clock()
        with self.lock:
            hits = self.hits.setdefault(visitor, deque())
            while hits and hits[0] <= now - self.window:  # forget requests outside the window
                hits.popleft()
            if len(hits) >= self.limit:
                return hits[0] + self.window - now          # when the oldest one expires
            hits.append(now)
            if len(self.hits) > 10_000:                      # don't let memory grow forever
                self.hits = {k: v for k, v in self.hits.items() if v and v[-1] > now - self.window}
            return 0.0


per_minute = RateLimiter(settings.rate_limit_per_minute, 60)
per_day = RateLimiter(settings.rate_limit_per_day, 24 * 60 * 60)


def visitor_id(request: Request) -> str:
    # The IP address of whoever connected. NOTE: behind a reverse proxy (nginx, Cloudflare)
    # this is the PROXY's address, so everyone would share one limit. In that case, run
    # uvicorn with --proxy-headers --forwarded-allow-ips=<proxy ip> so it reads the real one.
    return request.client.host if request.client else "unknown"


def limit_chat(request: Request) -> None:
    """FastAPI dependency for the chat endpoints."""
    visitor = visitor_id(request)
    wait = per_minute.check(visitor)
    if not wait:
        wait = per_day.check(visitor)
        if wait:
            # Over the daily limit: give back the per-minute slot we just used.
            with per_minute.lock:
                per_minute.hits[visitor].pop()
    if wait:
        seconds = math.ceil(wait)
        raise HTTPException(
            429,
            detail=_too_fast_message(seconds),
            headers={"Retry-After": str(seconds)},  # the standard way to say "try again in N seconds"
        )


def _too_fast_message(seconds: int) -> str:
    # Written in Nadia's voice: this text is shown to the customer.
    if seconds <= 90:
        return f"You're sending messages a little faster than I can keep up with 😅 Could you try again in {seconds} seconds?"
    return (f"We've chatted a lot today, so I need to pause here 🙏 For anything urgent, our team is on "
            f"{settings.support_contact}.")
