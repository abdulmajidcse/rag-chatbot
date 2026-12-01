# Gulmohor Home: a RAG customer-support chatbot

A learning project that shows how **RAG (Retrieval-Augmented Generation)**, a **vector
database**, and a **generative AI model** work together. It is a live-chat assistant
called "Nadia" for a fictional Bangladeshi home-goods store. Customers chat with her
like a real person, and she answers from the store's own documents.

- **LLM and embeddings:** [OpenRouter](https://openrouter.ai) (one API key for both)
- **Vector DB:** [ChromaDB](https://www.trychroma.com), embedded and saved in `./data/chroma`
- **Server:** FastAPI. **UI:** a single HTML page.

👉 **New to RAG? Read [LEARN.md](LEARN.md).**

## Quick start

Requires **Python 3.14** (ChromaDB's dependency `onnxruntime` has no Python 3.15 build yet).

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then set OPENROUTER_API_KEY in .env

python -m scripts.ingest          # index ./knowledge_base into ChromaDB
uvicorn app.main:app --reload     # start the server
```

- Chat: <http://localhost:8000> (toggle **Behind the scenes** to watch RAG work)
- API docs: <http://localhost:8000/docs>
- Step-by-step walkthrough in the terminal: `python -m scripts.explain_rag "your question"`

If the vector DB is empty, the server also indexes the knowledge base on startup.

## Project layout

```
app/
  config.py        all settings (read from .env)
  loaders.py       1. file → text sections             ┐
  chunking.py      2. sections → chunks                │ ingestion
  embeddings.py    3. text → vectors (OpenRouter)      │
  vector_store.py  4. ChromaDB: store + search         │
  ingest.py        runs steps 1 to 4                   ┘
  retriever.py     rewrite query → embed → search → filter  ┐
  prompts.py       persona, rules, prompt building          │ answering
  llm.py           chat completion (OpenRouter)             │
  rag.py           retrieve → augment → generate            ┘
  openrouter.py    shared HTTP client
  main.py          FastAPI routes
static/index.html  the chat page
knowledge_base/    the store's documents: what the bot knows
scripts/           ingest.py (CLI indexer), explain_rag.py (guided tour)
tests/             offline tests (fake embedder + fake LLM)
```

## Changing what the bot knows

Edit or add files in `knowledge_base/` (`.md`, `.json`, `.csv`, `.txt`, `.pdf`), then
run `python -m scripts.ingest`. You can also upload a file with `POST /documents` (needs the admin key).
After changing `EMBEDDING_MODEL`, `CHUNK_SIZE`, or `CHUNK_OVERLAP`, run
`python -m scripts.ingest --reset`.

## Security

- **Admin endpoints** (`/documents`, `/reindex`, `/search`) require the header
  `X-Admin-Key: <ADMIN_API_KEY from .env>`. In <http://localhost:8000/docs>, click
  **Authorize** and paste the key once. Without a key, anyone could upload a fake policy
  and Nadia would repeat it to customers (knowledge-base poisoning).
- **Chat** is rate-limited per visitor (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`).
  Also set a credit limit on your OpenRouter key: per-visitor limits can't stop abuse
  spread across many IP addresses.
- **Privacy:** `OPENROUTER_ZDR=true` sends requests only to providers that don't store them.

## Tests

```bash
pytest
```

The tests make no API calls. They swap in a fake embedder and a fake LLM, while
ChromaDB, chunking, retrieval, and the API run for real.
