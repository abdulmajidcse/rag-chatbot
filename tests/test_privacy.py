"""Zero Data Retention: every request to OpenRouter must carry {"provider": {"zdr": true}}."""
import dataclasses

import pytest

from app import openrouter
from app.config import settings


@pytest.fixture
def captured(monkeypatch):
    """Capture the JSON body of every HTTP request instead of sending it."""
    sent = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(openrouter.httpx, "post", lambda url, json, **kw: sent.append(json) or FakeResponse())
    return sent


def test_zdr_is_on_by_default():
    assert settings.zdr is True


def test_every_request_type_carries_the_zdr_rule(captured):
    openrouter.post("embeddings", {"model": "m", "input": ["x"]})          # embeddings
    openrouter.post("chat/completions", {"model": "m", "messages": []})   # chat
    assert len(captured) == 2
    assert all(body["provider"] == {"zdr": True} for body in captured)


def test_zdr_keeps_other_provider_rules():
    body = openrouter.with_privacy({"model": "m", "provider": {"order": ["openai"]}})
    assert body["provider"] == {"order": ["openai"], "zdr": True}


def test_zdr_can_be_turned_off(monkeypatch, captured):
    monkeypatch.setattr(openrouter, "settings", dataclasses.replace(settings, zdr=False))
    openrouter.post("embeddings", {"model": "m", "input": ["x"]})
    assert "provider" not in captured[0]
