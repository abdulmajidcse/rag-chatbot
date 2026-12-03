"""
retriever.py — the RETRIEVAL step: find the chunks that can answer the question.
==================================================================================

    "koto din lage sylhet e?"           customer's message (Banglish)
        |  1. rewrite (LLM)             -> "delivery time to Sylhet"
        v
        |  2. embed (embedding model)   -> [0.021, -0.066, ...]
        v
        |  3. vector search (ChromaDB)  -> 4 nearest chunks with similarity scores
        v
        |  4. filter by min similarity  -> drop the weak matches
        v
    chunks to give to the LLM

Step 4 matters: the vector DB ALWAYS returns top_k results, even when nothing is
relevant (it returns the "least bad" ones). Without a threshold, "what's the
weather?" would pull in random shipping text and confuse the model.

Step 1 also works as a GATE. Besides a search query, the rewrite can answer:
    NONE        small talk ("thanks!")             -> skip the search, just chat
    OFF_TOPIC   not about the store ("who won?")   -> skip the search, Nadia declines
Keeping the bot on-topic needs this gate AND the scope rule in prompts.PERSONA.
If the rewrite fails we search with the raw question, and the persona rule alone
still stops an off-topic answer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from . import embeddings, llm, vector_store
from .config import settings
from .openrouter import OpenRouterError
from .prompts import build_rewrite_messages
from .vector_store import SearchResult

log = logging.getLogger(__name__)

# What rewrite_query() returns for a message that isn't about the store.
OFF_TOPIC = "OFF_TOPIC"


@dataclass
class Retrieval:
    """Everything that happened during retrieval, kept so the UI can show it."""

    question: str
    search_query: str | None  # None = no search (small talk or off-topic)
    used: list[SearchResult] = field(default_factory=list)  # passed to the LLM
    rejected: list[SearchResult] = field(default_factory=list)  # below threshold
    off_topic: bool = False  # True = not about the store, Nadia will decline


def rewrite_query(history: list[dict[str, str]], question: str) -> str | None:
    """Return a standalone search query, None if no lookup is needed, or OFF_TOPIC."""
    if not settings.rewrite_query:
        return question
    try:
        query = llm.chat(build_rewrite_messages(history, question), temperature=0, max_tokens=60,
                         timeout=settings.rewrite_timeout)
    except OpenRouterError as exc:
        # Rewriting is a nice-to-have. If it fails or is too slow (REWRITE_TIMEOUT), search
        # with the customer's own words: a slightly worse search beats a long wait or no answer.
        log.warning("Query rewrite failed, searching with the raw question instead: %s", exc)
        return question
    query = query.strip().strip('"').strip()
    label = query.upper().rstrip(".")
    if label == "NONE":
        return None
    if label in (OFF_TOPIC, "OFF-TOPIC", "OFFTOPIC"):
        return OFF_TOPIC
    return query or question


def retrieve(question: str, history: list[dict[str, str]] | None = None) -> Retrieval:
    history = history or []
    search_query = rewrite_query(history, question)                        # 1. rewrite
    if search_query == OFF_TOPIC:
        return Retrieval(question=question, search_query=None, off_topic=True)
    if search_query is None:
        return Retrieval(question=question, search_query=None)

    query_vector = embeddings.embed_query(search_query)                    # 2. embed
    results = vector_store.search(query_vector, top_k=settings.top_k)     # 3. search

    used = [r for r in results if r.similarity >= settings.min_similarity]  # 4. filter
    rejected = [r for r in results if r.similarity < settings.min_similarity]
    return Retrieval(question=question, search_query=search_query, used=used, rejected=rejected)
