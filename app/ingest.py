"""
ingest.py — the INGESTION pipeline: file -> sections -> chunks -> vectors -> DB.
===================================================================================

This runs BEFORE anyone chats: on startup (if the DB is empty), from the command
line (`python -m scripts.ingest`), or when a file is uploaded through the API.

    products.json
        |  loaders.load_file()          structure-aware text extraction
        v
    10 sections (one per product)
        |  chunking.chunk_sections()    split anything too long
        v
    10 chunks
        |  embeddings.embed_texts()     1 API call -> 10 vectors x 1536 numbers
        v
    vector_store.add_chunks()           saved in ./data/chroma
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from . import embeddings, vector_store
from .chunking import chunk_sections
from .config import settings
from .loaders import SUPPORTED_EXTENSIONS, load_file

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    document_id: str
    source: str
    sections: int
    chunks: int


def ingest_file(filename: str, content: bytes) -> IngestReport:
    """Index one file. Re-ingesting the same filename replaces its old chunks."""
    source = Path(filename).name
    document_id = source  # simple and readable; the same file name = the same document

    sections = load_file(source, content)                  # 1. LOAD
    chunks = chunk_sections(document_id, sections)         # 2. CHUNK
    for chunk in chunks:                                   #    tag each chunk with its origin
        chunk.metadata.update({"document_id": document_id, "source": source})
    vectors = embeddings.embed_texts([c.text for c in chunks]) if chunks else []  # 3. EMBED

    vector_store.delete_document(document_id)              # remove the old version, if any
    vector_store.add_chunks(chunks, vectors)               # 4. STORE

    log.info("Indexed %s: %d sections -> %d chunks", source, len(sections), len(chunks))
    return IngestReport(document_id, source, len(sections), len(chunks))


def ingest_knowledge_base(folder: Path = settings.knowledge_base_dir, reset: bool = False) -> list[IngestReport]:
    """Index every supported file in the knowledge_base folder."""
    if reset:
        vector_store.reset()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    return [ingest_file(path.name, path.read_bytes()) for path in files]
