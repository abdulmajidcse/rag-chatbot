"""
openrouter.py — the single place that talks HTTP to OpenRouter.
================================================================

We use two OpenRouter endpoints:

  POST /embeddings          text  -> vectors   (used by embeddings.py)
  POST /chat/completions    chat  -> answer    (used by llm.py)

Both follow the OpenAI API format, which is why many tutorials' code works with
OpenRouter by just changing the base URL and the key.

PRIVACY: every request gets {"provider": {"zdr": true}} added (see with_privacy() and
OPENROUTER_ZDR in config.py), so customer messages only go to providers that don't keep them.

"""
from __future__ import annotations

from typing import Any

import httpx

from .config import settings


class OpenRouterError(RuntimeError):
    """Raised for any problem talking to OpenRouter. `status` maps to an HTTP code."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def post(path: str, payload: dict[str, Any], timeout: float = 60) -> dict[str, Any]:
    try:
        response = httpx.post(_url(path), headers=_headers(), json=with_privacy(payload), timeout=timeout)
    except httpx.TimeoutException as exc:
        raise OpenRouterError(f"No response within {timeout:g} seconds", status=504) from exc
    except httpx.HTTPError as exc:
        raise OpenRouterError(f"Could not reach OpenRouter: {exc}") from exc

    _raise_for_status(response)
    data = response.json()
    _raise_if_error_object(data)
    return data


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def with_privacy(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Add OpenRouter's provider rule {"zdr": true} (Zero Data Retention: only send the
    request to providers that don't store it) when OPENROUTER_ZDR is on. Every request
    goes through here (chat and embeddings), so none can skip the rule.
    """
    if not settings.zdr:
        return payload
    return {**payload, "provider": {**payload.get("provider", {}), "zdr": True}}


def _headers() -> dict[str, str]:
    if not settings.openrouter_api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set. Add it to your .env file.", status=503)
    return {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        # Optional: shows your app's name on the OpenRouter dashboard.
        "X-Title": settings.app_name,
    }


def _url(path: str) -> str:
    return f"{settings.openrouter_base_url.rstrip('/')}/{path.lstrip('/')}"


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code == 429:
        raise OpenRouterError("OpenRouter rate limit hit. Wait a moment and try again.", status=429)
    if response.status_code >= 400:
        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            detail = response.text
        raise OpenRouterError(f"OpenRouter error ({response.status_code}): {detail}", status=502)


def _raise_if_error_object(data: Any) -> None:
    # OpenRouter sometimes returns HTTP 200 with an error object inside.
    if isinstance(data, dict) and "error" in data:
        error = data["error"]
        raise OpenRouterError(f"OpenRouter error: {error.get('message', error) if isinstance(error, dict) else error}")
