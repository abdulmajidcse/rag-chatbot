"""
config.py — every setting in one place.
==========================================

All values come from environment variables (loaded from the `.env` file), with
sensible defaults. Other modules import `settings` from here instead of calling
os.getenv() themselves, so you can see every knob the app has in one file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains `app/`.
BASE_DIR = Path(__file__).resolve().parent.parent

# Read `.env` into os.environ. Real environment variables win over the file.
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # ---- OpenRouter: one API key, two kinds of model ----------------------
    # OpenRouter is a gateway: one API that forwards your request to many
    # model providers (OpenAI, Anthropic, Qwen, Meta, ...).
    openrouter_api_key: str = _env("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    app_name: str = _env("OPENROUTER_APP_NAME", "Gulmohor Home Support")

    # PRIVACY. OpenRouter forwards each request to a "provider" (the company actually
    # running the model), and that company receives the customer's message: names,
    # phone numbers, order numbers. With ZDR (Zero Data Retention) on, OpenRouter only
    # uses providers that promise not to store requests. This applies to chat AND
    # embeddings (the customer's question is embedded too). A model with no ZDR
    # provider fails with "No endpoints found matching your data policy".
    zdr: bool = _env("OPENROUTER_ZDR", "true").lower() == "true"

    # The CHAT model writes the answers (the "G" in RAG: Generation).
    # Chosen by testing ~40 cheap models on this store's questions (2026-11-30):
    # gpt-6-luna never invented products or contacts, and got price/delivery
    # calculations right (cheaper upstage/solar-mini-4-5 sometimes didn't).
    # Measured cost: about $0.14 per 1,000 customer messages.
    chat_model: str = _env("OPENROUTER_MODEL", "openai/gpt-6-luna")
    # Seconds to wait for the model before giving up.
    chat_timeout: float = float(_env("CHAT_TIMEOUT", "30"))
    # The query rewrite (retriever.py) gets a much shorter limit. It's optional: if it's
    # slow we just search with the customer's own words. gpt-6-luna is served only by
    # Azure under ZDR, and Azure occasionally stalls for 10-30 s on a request that
    # normally takes ~2 s. This keeps a stall from adding 30 s to the customer's wait.
    rewrite_timeout: float = float(_env("REWRITE_TIMEOUT", "8"))
    # Temperature = randomness. Low = predictable and factual; high = creative.
    # 0.4 keeps facts stable but lets the wording sound natural, not robotic.
    temperature: float = float(_env("CHAT_TEMPERATURE", "0.4"))
    max_tokens: int = int(_env("OPENROUTER_MAX_TOKENS", "600"))
    # "Thinking" models (Qwen3.5, DeepSeek-R1, ...) can write hidden reasoning before
    # answering. That reasoning counts against max_tokens: with some providers it
    # used up the whole budget and the reply came back EMPTY. A support chat needs
    # quick, short answers, so we turn reasoning off by default.
    reasoning: bool = _env("CHAT_REASONING", "false").lower() == "true"

    # The EMBEDDING model turns text into vectors (lists of numbers) so that
    # text with similar MEANING ends up with similar numbers.
    # IMPORTANT: if you change this, you must re-index (vectors from different
    # models are not comparable). The app checks this for you.
    embedding_model: str = _env("EMBEDDING_MODEL", "openai/text-embedding-3-small")

    # ---- Vector database (ChromaDB) --------------------------------------
    chroma_dir: Path = Path(_env("CHROMA_DIR", str(BASE_DIR / "data" / "chroma")))
    collection_name: str = _env("CHROMA_COLLECTION", "store_knowledge")

    # ---- Retrieval (the "R" in RAG) --------------------------------------
    # How many chunks to fetch from the vector DB per question.
    top_k: int = int(_env("RAG_TOP_K", "4"))
    # Cosine similarity runs from -1 to 1 (in practice ~0 to 1 for text).
    # Chunks scoring below this are treated as "not relevant" and dropped.
    # Measured with text-embedding-3-small on our store data:
    #   good matches ~0.40-0.65, off-topic questions ("who won the match?") ~0.10-0.30.
    # Different embedding models use different ranges, so re-check if you switch.
    min_similarity: float = float(_env("RAG_MIN_SIMILARITY", "0.30"))
    # Rewrite follow-up questions ("how much is it?") into standalone ones
    # ("how much is the Bamboo Weave Table Lamp?") before searching.
    rewrite_query: bool = _env("RAG_REWRITE_QUERY", "true").lower() == "true"
    # How many past messages to send to the chat model as memory.
    history_turns: int = int(_env("CHAT_HISTORY_MESSAGES", "10"))

    # ---- Chunking (splitting documents) ----------------------------------
    chunk_size: int = int(_env("CHUNK_SIZE", "800"))  # characters
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "120"))  # characters

    # ---- Ingestion --------------------------------------------------------
    knowledge_base_dir: Path = Path(_env("KNOWLEDGE_BASE_DIR", str(BASE_DIR / "knowledge_base")))
    max_upload_bytes: int = int(_env("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

    # ---- The assistant's persona ------------------------------------------
    assistant_name: str = _env("ASSISTANT_NAME", "Nadia")
    store_name: str = _env("STORE_NAME", "Gulmohor Home")

    # ---- Security (see security.py) ----------------------------------------
    # Secret for the admin endpoints (/documents, /reindex, /search). Empty = they're disabled.
    # Generate one with:  python -c "import secrets; print(secrets.token_urlsafe(32))"
    admin_api_key: str = _env("ADMIN_API_KEY", "")
    # Chat messages allowed per visitor (IP address).
    rate_limit_per_minute: int = int(_env("RATE_LIMIT_PER_MINUTE", "10"))
    rate_limit_per_day: int = int(_env("RATE_LIMIT_PER_DAY", "300"))

    # Shown to customers when the AI can't answer (model down, timeout), so they can reach a human.
    support_contact: str = _env("SUPPORT_CONTACT", "WhatsApp +880 1700-000000 or support@gulmohorhome.example")


settings = Settings()
