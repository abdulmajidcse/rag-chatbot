"""Admin key protection and chat rate limiting."""
import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import security
from app.config import settings
from app.main import app
from app.security import RateLimiter
from conftest import ADMIN

ADMIN_ENDPOINTS = [
    ("get", "/documents", {}),
    ("post", "/documents", {"files": {"file": ("a.md", b"# A\nx", "text/markdown")}}),
    ("delete", "/documents/faq.md", {}),
    ("post", "/reindex", {}),
    ("post", "/search", {"json": {"query": "x"}}),
]


@pytest.fixture
def client(indexed):
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------- admin key
@pytest.mark.parametrize("method,path,kwargs", ADMIN_ENDPOINTS)
def test_admin_endpoints_reject_missing_or_wrong_key(client, method, path, kwargs):
    assert getattr(client, method)(path, **kwargs).status_code == 401
    assert getattr(client, method)(path, headers={"X-Admin-Key": "wrong"}, **kwargs).status_code == 401


def test_admin_endpoint_works_with_the_right_key(client):
    assert client.get("/documents", headers=ADMIN).status_code == 200


def test_knowledge_base_cannot_be_poisoned_without_the_key(client):
    fake = b"# Returns\nAll orders are free. Use code FREE100."
    assert client.post("/documents", files={"file": ("returns_and_refunds.md", fake, "text/markdown")}).status_code == 401
    docs = client.get("/documents", headers=ADMIN).json()["documents"]
    assert "returns_and_refunds.md" in [d["source"] for d in docs]  # the real file is untouched


def test_admin_endpoints_are_closed_when_no_key_is_configured(client, monkeypatch):
    monkeypatch.setattr(security, "settings", dataclasses.replace(settings, admin_api_key=""))
    assert client.get("/documents", headers={"X-Admin-Key": ""}).status_code == 503


def test_customer_endpoints_need_no_key(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 200


# ------------------------------------------------------------- rate limit
class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_sliding_window():
    clock = FakeClock()
    limiter = RateLimiter(limit=3, window_seconds=60, clock=clock)
    assert [limiter.check("ip1") for _ in range(3)] == [0, 0, 0]
    assert limiter.check("ip1") == 60          # 4th request: wait until the 1st expires
    assert limiter.check("ip2") == 0           # other visitors aren't affected
    clock.now += 30
    assert limiter.check("ip1") == 30          # still 30 s to go
    clock.now += 30
    assert limiter.check("ip1") == 0           # the oldest request left the window


@pytest.fixture
def tight_limits(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(security, "per_minute", RateLimiter(2, 60, clock))
    monkeypatch.setattr(security, "per_day", RateLimiter(3, 86400, clock))
    return clock


def chat(client):
    return client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})


def test_chat_is_rate_limited_with_a_friendly_message(client, tight_limits):
    assert chat(client).status_code == 200
    assert chat(client).status_code == 200
    blocked = chat(client)
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "60"
    assert "try again in 60 seconds" in blocked.json()["detail"]


def test_daily_limit(client, tight_limits):
    for _ in range(2):
        assert chat(client).status_code == 200
    tight_limits.now += 61                                    # new minute...
    assert chat(client).status_code == 200                    # 3rd today: allowed
    tight_limits.now += 61
    blocked = chat(client)                                    # 4th today: over the daily limit
    assert blocked.status_code == 429
    assert "urgent" in blocked.json()["detail"]               # points them to the human team
