"""
main.py — the web server (FastAPI). It is a thin layer over the RAG modules.
==============================================================================

Run:   uvicorn app.main:app --reload
Then:  http://localhost:8000        the chat page (static/index.html)
       http://localhost:8000/docs   interactive API docs: try every endpoint

Endpoints
  POST   /chat                 the customer chat (full RAG pipeline)                             [rate-limited]
  POST   /search               raw vector search only: great for experimenting                   [admin key]
  GET    /documents            what's in the vector DB                                           [admin key]
  POST   /documents            upload a file to index                                            [admin key]
  DELETE /documents/{id}       remove a file's chunks                                            [admin key]
  POST   /reindex              rebuild the DB from ./knowledge_base                              [admin key]
  GET    /health               status + config

Security (app/security.py): admin endpoints need the header X-Admin-Key (in /docs, click
"Authorize" and paste ADMIN_API_KEY). Chat endpoints are limited per visitor.

The endpoints are plain `def` (not `async def`). FastAPI runs them in a thread
pool, so blocking HTTP calls to OpenRouter don't freeze the server.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import embeddings, ingest, rag, vector_store
from .config import BASE_DIR, settings
from .openrouter import OpenRouterError
from .prompts import SORRY_MESSAGE
from .security import limit_chat, require_admin
from .vector_store import SearchResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s: %(message)s")
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # First run: the vector DB is empty, so index the knowledge base automatically.
    if vector_store.count() == 0 and settings.openrouter_api_key:
        log.info("Vector DB is empty. Indexing %s ...", settings.knowledge_base_dir)
        try:
            reports = ingest.ingest_knowledge_base()
            log.info("Indexed %d files, %d chunks.", len(reports), sum(r.chunks for r in reports))
        except OpenRouterError as exc:
            log.error("Could not index the knowledge base: %s", exc)
    if warning := vector_store.check_embedding_model():
        log.warning(warning)
    yield


app = FastAPI(title=f"{settings.store_name} support chatbot (RAG)", lifespan=lifespan)


# Developer endpoints (/search, /documents, /reindex) show the real error: you need it to debug.
# The customer-facing /chat endpoint never does (see chat() below).
@app.exception_handler(OpenRouterError)
async def openrouter_error(_: Request, exc: OpenRouterError):
    return JSONResponse(status_code=exc.status, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Request / response shapes (Pydantic validates incoming JSON for us)
# ---------------------------------------------------------------------------
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)


def _result_json(r: SearchResult) -> dict:
    return {
        "source": r.metadata.get("source"),
        "section": r.metadata.get("section") or r.metadata.get("name"),
        "similarity": r.similarity,
        "text": r.text,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "assistant": settings.assistant_name,
        "store": settings.store_name,
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "api_key_configured": bool(settings.openrouter_api_key),
        "chunks_in_vector_db": vector_store.count(),
        "warning": vector_store.check_embedding_model(),
    }


def _trace(retrieval) -> dict:
    """The 'Behind the scenes' data for the UI's learning panel."""
    return {
        "search_query": retrieval.search_query,
        "off_topic": retrieval.off_topic,
        "used_chunks": [_result_json(r) for r in retrieval.used],
        "rejected_chunks": [_result_json(r) for r in retrieval.rejected],
        "min_similarity": settings.min_similarity,
    }


def _customer_messages(request: ChatRequest) -> list[dict[str, str]]:
    messages = [m.model_dump() for m in request.messages]
    if messages[-1]["role"] != "user":
        raise HTTPException(400, "The last message must be from the user.")
    return messages


@app.post("/chat", dependencies=[Depends(limit_chat)])
def chat(request: ChatRequest):
    messages = _customer_messages(request)

    try:
        result = rag.answer(messages)
    except Exception:
        # Customers never see technical errors ("OpenRouter error 502", "API key missing").
        # The full details and traceback go to the server log for you; the customer gets a
        # calm message from Nadia with a way to reach a human.
        log.exception("Chat failed. The customer was shown the apology message.")
        return JSONResponse(status_code=503, content={"detail": SORRY_MESSAGE})

    # `behind_the_scenes` is for learning: the UI shows it when you open the panel.
    return {"reply": result.reply, "behind_the_scenes": {**_trace(result.retrieval), "chat_model": settings.chat_model}}


@app.post("/search", dependencies=[Depends(require_admin)])
def search(request: SearchRequest):
    """Embed a query and return the nearest chunks, with no LLM involved."""
    vector = embeddings.embed_query(request.query)
    results = vector_store.search(vector, top_k=request.top_k)
    return {
        "query": request.query,
        "vector_preview": [round(x, 4) for x in vector[:8]],
        "vector_dimensions": len(vector),
        "results": [_result_json(r) for r in results],
    }


@app.get("/documents", dependencies=[Depends(require_admin)])
def list_documents():
    return {"documents": vector_store.list_documents(), "total_chunks": vector_store.count()}


@app.post("/documents", dependencies=[Depends(require_admin)])
def upload_document(file: UploadFile = File(...)):
    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "File is too large.")
    try:
        report = ingest.ingest_file(file.filename or "upload.txt", content)
    except ValueError as exc:  # unsupported type or bad JSON
        raise HTTPException(400, str(exc)) from exc
    return report.__dict__


@app.delete("/documents/{document_id}", dependencies=[Depends(require_admin)])
def delete_document(document_id: str):
    deleted = vector_store.delete_document(document_id)
    if not deleted:
        raise HTTPException(404, "Document not found.")
    return {"deleted_chunks": deleted}


@app.post("/reindex", dependencies=[Depends(require_admin)])
def reindex():
    reports = ingest.ingest_knowledge_base(reset=True)
    return {"documents": [r.__dict__ for r in reports], "total_chunks": vector_store.count()}
