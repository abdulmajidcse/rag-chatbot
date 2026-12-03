# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

A learning project: a RAG customer-support chatbot ("Nadia") for a fictional Bangladeshi home-goods store, "Gulmohor Home". The owner is using it to learn RAG, vector DBs, and generative AI. Keep code readable and heavily commented in a teaching style: each module's docstring explains the concept it implements. Keep `LEARN.md` in sync when behaviour or defaults change; it quotes real numbers measured on this app (similarity scores, thresholds).

## Commands

Use Python **3.14**. ChromaDB depends on `onnxruntime`, which has no Python 3.15 wheel, and pip silently falls back to chromadb 0.3.x on 3.15.

```bash
source .venv/bin/activate                    # venv already built with python3.14
pip install -r requirements.txt
python -m scripts.ingest [--reset]           # index ./knowledge_base into ChromaDB (live OpenRouter calls)
uvicorn app.main:app --reload                # http://localhost:8000 (chat), /docs (API)
python -m scripts.explain_rag "question"     # prints every pipeline step on real data (live calls)
pytest                                       # all tests, offline
pytest tests/test_rag.py::test_api_chat      # single test
```

Use `--reset` after changing `EMBEDDING_MODEL`, `CHUNK_SIZE`, or `CHUNK_OVERLAP`. Vectors from different embedding models aren't comparable. `vector_store.check_embedding_model()` warns on a mismatch, using the model name stored in the collection metadata.

## Architecture

There are two pipelines, both in `app/`. Every module reads config from the frozen `settings` dataclass in `app/config.py`. It is built at import time from `.env`, so env vars must be set **before** importing `app`. `tests/conftest.py` relies on this.

- **Ingestion** (`ingest.py`): `loaders.load_file` → `chunking.chunk_sections` → `embeddings.embed_texts` → `vector_store.add_chunks`. Loaders are structure-aware: markdown splits per heading, with a `Title > Heading:` prefix in the chunk text, and a JSON list or CSV becomes one section per record, rendered as `Key: value` lines. `document_id` is the file name. Re-ingesting a file deletes its old chunks by the `document_id` metadata filter, then upserts. Chunk ids are `<document_id>::<n>`.
- **Answering** (`rag.answer`): `retriever.retrieve` (LLM query rewrite → embed → Chroma cosine search → drop results below `RAG_MIN_SIMILARITY`) → `prompts.build_answer_messages` (persona + rules + retrieved chunks in the system message, then chat history) → `llm.chat`. If the rewrite returns `NONE` (small talk), retrieval is skipped. If it returns `OFF_TOPIC` (not about the store), retrieval is skipped and `prompts.OFF_TOPIC_INSTRUCTION` replaces the STORE INFORMATION block so Nadia declines; `PERSONA` also carries a scope rule as a backstop for when the rewrite fails. `behind_the_scenes.off_topic` reports it.
- `openrouter.post` is the only HTTP client, used for both `/embeddings` and `/chat/completions`. It raises `OpenRouterError(status)`, which `main.py` maps to HTTP responses.
- `llm.chat` sends one request to `OPENROUTER_MODEL` and returns the reply text. It raises `OpenRouterError` on errors, timeouts (`CHAT_TIMEOUT`) or an empty reply. The query rewrite passes the shorter `REWRITE_TIMEOUT` (default 8 s). Under ZDR, `gpt-6-luna` is served only by Azure, which occasionally stalls for 10-30 s on a call that normally takes about 2 s (not language-specific). A slow rewrite falls back to the raw question rather than adding 30 s to the reply.
- Embeddings are computed by the app and passed to Chroma (`embedding_function=None`). The collection uses `hnsw.space = cosine`, and results are converted to `similarity = 1 - distance`.
- The server is stateless: `static/index.html` keeps the conversation and sends it in full on every `POST /chat`, which returns `reply` plus `behind_the_scenes` (rewritten query, used and rejected chunks with scores, and the model that answered) for the UI's learning panel. There is no streaming; it was removed on purpose. Assistant replies are rendered as Markdown with `marked` + `DOMPurify` (pinned cdnjs versions with SRI hashes); customer text stays `textContent`. Without the libraries the page falls back to plain text.
- FastAPI routes are sync `def` on purpose (blocking httpx runs in the threadpool).

## Gotchas

- `CHAT_REASONING=false` sends `reasoning: {enabled: false}`. With `qwen/qwen3.5-9b`, some OpenRouter providers (seen with Parasail) otherwise spend the whole `max_tokens` budget on hidden reasoning and return empty content. `llm.chat` raises on empty content rather than returning "". The opposite case also exists: `z-ai/glm-5.3-flash`, `openai/gpt-oss-120b` and `openrouter/free` *require* reasoning and return 400 when it's disabled.
- Privacy: `OPENROUTER_ZDR=true` (default) makes `openrouter.with_privacy()` add `provider: {zdr: true}` to *every* request: chat and embeddings. Models with no zero-data-retention provider return 404 "No endpoints found matching your data policy", (e.g. `inclusionai/ling-3.1-flash`), so check this before switching `OPENROUTER_MODEL`. Under ZDR, `text-embedding-3-small` is served by Azure, not OpenAI. Its vectors are effectively identical (cosine ≥ 0.995), and the DB was re-indexed under ZDR.
- Chat model choice: `openai/gpt-6-luna` (served by Azure under ZDR, about $0.14 per 1,000 messages), picked by running ~40 cheap models through this pipeline with ZDR on. The cheaper `upstage/solar-mini-4-5` was honest but got the free-delivery threshold wrong 1 time in 3 (a 2,450 BDT lamp is under the 3,000 BDT free-delivery minimum), while `gpt-6-luna` got it right 3/3. `openai/gpt-5-mini`, `gpt-5-nano` and `google/gemini-3.5-flash-lite` require reasoning; `google/gemini-2.5-flash` has no ZDR provider. Many cheap models invent products that aren't in the catalog: `openai/gpt-4o-mini`, `openai/gpt-4.1-mini`, `deepseek/deepseek-v4-flash`, `amazon/nova-lite-v1`, and even after the "Products:" rule in `PERSONA`, `google/gemini-2.5-flash-lite` and `google/gemma-3-27b-it`. `qwen/qwen3.7-flash` invented support contact details. Before switching, test off-topic product questions ("do you sell sofas?", "wardrobe ache?").
- The similarity threshold depends on the embedding model. With `text-embedding-3-small`: relevant results score about 0.40 to 0.65, off-topic about 0.10 to 0.30, default 0.30. The tests' fake bag-of-words embedder scores lower, so `conftest.py` sets 0.2.
- Tests monkeypatch `embeddings.embed_texts` and `llm.chat` (`FakeChat` detects the rewrite prompt by the `"Search query:"` marker in `prompts.REWRITE_PROMPT`). Keep that marker if you edit the prompt. ChromaDB runs for real in a temp dir.
- Security (`app/security.py`): `/documents` (all methods), `/reindex` and `/search` use `Depends(require_admin)` and need the `X-Admin-Key` header to match `ADMIN_API_KEY`. If `ADMIN_API_KEY` is empty they return 503 (closed, not open). `/chat` uses `Depends(limit_chat)`: an in-memory sliding window per client IP (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`) that returns 429 with a customer-facing `detail` and `Retry-After`. The page shows that `detail`. Counts reset on restart and aren't shared across processes. Behind a proxy, uvicorn needs `--proxy-headers`, or every visitor shares one IP. In tests, `conftest.py` sets `ADMIN_API_KEY=test-admin-key` (send `conftest.ADMIN` headers) and high rate limits; `test_security.py` swaps in tight `RateLimiter`s with a fake clock.
- Customers never see technical errors. `/chat` catches every exception, logs it with `log.exception`, and returns 503 `{"detail": prompts.SORRY_MESSAGE}`. The page shows only that string, or its own `OFFLINE_MESSAGE` for network or other failures. Developer endpoints (`/search`, `/documents`, `/reindex`) still return real error text through the `OpenRouterError` handler. A failed query rewrite isn't fatal: `retriever.rewrite_query` falls back to the raw question.
- Persona rule: Nadia sounds human but must admit being a virtual assistant when sincerely asked. Keep this in `prompts.PERSONA`.
