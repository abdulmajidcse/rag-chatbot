"""
llm.py — the GENERATION step: send messages to a chat model, get text back.
=============================================================================

A chat model receives a LIST of messages, each with a role:

    system     hidden instructions: who the assistant is and how it behaves
    user       what the customer typed
    assistant  what the bot said earlier (this is how it "remembers")

The model has NO memory between requests. Every request must include the whole
conversation it should know about. RAG adds one more thing: the retrieved
knowledge-base passages, which we put in the system message (see prompts.py).

If the request fails (model down, timeout after CHAT_TIMEOUT seconds, empty reply),
an OpenRouterError is raised. main.py logs it and shows the customer a friendly apology.
"""
from __future__ import annotations

from . import openrouter
from .config import settings


def chat(messages: list[dict[str, str]], temperature: float | None = None, max_tokens: int | None = None,
         timeout: float | None = None) -> str:
    """Send the messages to OPENROUTER_MODEL and return its reply text."""
    data = openrouter.post(
        "chat/completions",
        {
            "model": settings.chat_model,
            "messages": messages,
            "temperature": settings.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or settings.max_tokens,
            # OpenRouter's unified switch for "thinking" models (see config.py).
            "reasoning": {"enabled": settings.reasoning},
        },
        timeout=timeout or settings.chat_timeout,
    )
    try:
        choice = data["choices"][0]
        content = (choice["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise openrouter.OpenRouterError("OpenRouter returned an unexpected response shape.") from exc
    if not content:
        raise openrouter.OpenRouterError(
            f"empty reply (finish_reason={choice.get('finish_reason')}). If it is a thinking model, "
            "keep CHAT_REASONING=false or raise OPENROUTER_MAX_TOKENS."
        )
    return content
