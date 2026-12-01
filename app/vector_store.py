"""
vector_store.py — STEP 4 of ingestion: store vectors in ChromaDB and search them.
====================================================================================

WHAT IS A VECTOR DATABASE?
A normal database answers "find rows WHERE price < 1000" (exact matches).
A vector database answers "find the rows whose vectors are CLOSEST to this
vector" (nearest neighbours), which, with embeddings, means "closest in meaning".

Each record we store in ChromaDB has four parts:

    id         "shipping_policy.md::3"            unique key
    embedding  [0.015, -0.079, ...]               the vector (what is searched)
    document   "Shipping Policy > Delivery..."    the original text (what the LLM reads)
    metadata   {"source": "shipping_policy.md"}   extra fields (filters, citations)

HOW IS SEARCH FAST?
Comparing the question against every stored vector one by one is fine for 1,000
chunks but slow for 10 million. ChromaDB builds an HNSW index (Hierarchical
Navigable Small World): a graph of vectors linked to their near neighbours,
which lets it jump quickly toward the closest ones. It is "approximate" nearest-
neighbour search: extremely fast, and almost always finds the true best matches.

DISTANCE vs SIMILARITY
We configure the collection with `space: cosine`. Chroma returns a DISTANCE,
where smaller = closer:   distance = 1 - cosine_similarity.
We convert it back to similarity (bigger = better) because it's easier to read.

NOTE: We compute embeddings ourselves (embeddings.py) and hand them to Chroma,
so you can see that step. Chroma can also embed for you, but that hides it.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import chromadb

from .chunking import Chunk
from .config import settings


@dataclass
class SearchResult:
    id: str
    text: str
    metadata: dict[str, Any]
    similarity: float  # cosine similarity, 1.0 = identical meaning


@lru_cache(maxsize=1)
def get_collection() -> chromadb.Collection:
    """Open (or create) the collection. A collection is like a table."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))  # saved on disk
    return client.get_or_create_collection(
        name=settings.collection_name,
        embedding_function=None,  # we always pass our own vectors
        configuration={"hnsw": {"space": "cosine"}},
        # Remember which embedding model filled this collection (see check below).
        metadata={"embedding_model": settings.embedding_model},
    )


def check_embedding_model() -> str | None:
    """Return a warning if the collection was built with a different embedding model."""
    collection = get_collection()
    stored = (collection.metadata or {}).get("embedding_model")
    if stored and stored != settings.embedding_model and collection.count() > 0:
        return (f"The vector DB was built with '{stored}' but EMBEDDING_MODEL is "
                f"'{settings.embedding_model}'. Run: python -m scripts.ingest --reset")
    return None


def add_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Insert or update chunks. `upsert` = update if the id exists, else insert."""
    if not chunks:
        return
    get_collection().upsert(
        ids=[c.id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )


def search(query_vector: list[float], top_k: int = settings.top_k) -> list[SearchResult]:
    """Find the `top_k` chunks whose vectors are closest to `query_vector`."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    # Chroma supports many queries at once, so every field is a list of lists.
    # We sent one query, so we take element [0].
    return [
        SearchResult(id=id_, text=doc, metadata=meta or {}, similarity=round(1 - dist, 4))
        for id_, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def delete_document(document_id: str) -> int:
    """Delete every chunk of one document (metadata filter). Returns how many."""
    collection = get_collection()
    existing = collection.get(where={"document_id": document_id}, include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    return len(existing["ids"])


def list_documents() -> list[dict[str, Any]]:
    """Group the stored chunks by document so we can show what's in the DB."""
    records = get_collection().get(include=["metadatas"])
    documents: dict[str, dict[str, Any]] = {}
    for meta in records["metadatas"]:
        meta = meta or {}
        doc_id = meta.get("document_id", "unknown")
        entry = documents.setdefault(doc_id, {"document_id": doc_id, "source": meta.get("source", doc_id), "chunks": 0})
        entry["chunks"] += 1
    return sorted(documents.values(), key=lambda d: d["source"])


def count() -> int:
    return get_collection().count()


def reset() -> None:
    """Delete the whole collection (used when re-indexing from scratch)."""
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection(settings.collection_name)
    except Exception:  # collection didn't exist; nothing to delete
        pass
    get_collection.cache_clear()
