"""
chunking.py — STEP 2 of ingestion: cut sections into small chunks.
===================================================================

Why chunk at all? Why not embed a whole document?

 1. An embedding is ONE vector for the whole input. A 10-page document squeezed
    into one vector becomes a blurry "average" of every topic in it, and
    matches nothing well. Small chunks keep a sharp meaning.
 2. We paste the retrieved chunks into the LLM prompt. Small chunks mean we send
    only the relevant paragraphs: cheaper, faster, and less distracting for the model.
 3. Embedding models have an input limit (thousands of tokens).

Why OVERLAP? If we cut at exactly every 800 characters, a sentence like "Free
delivery on orders over 3,000 BDT" could be split across two chunks and lost.
Repeating the last ~120 characters at the start of the next chunk keeps sentences
near the boundary intact in at least one chunk.

Trade-off to experiment with (CHUNK_SIZE in .env):
  too small -> chunks lose context ("It costs 70 BDT." — what does?)
  too large -> blurry vectors and wasted prompt space
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .config import settings
from .loaders import Section


@dataclass
class Chunk:
    id: str  # unique and stable: "<document_id>::<number>"
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_sections(
    document_id: str,
    sections: list[Section],
    size: int = settings.chunk_size,
    overlap: int = settings.chunk_overlap,
) -> list[Chunk]:
    """Split every section into chunks of at most `size` characters."""
    chunks: list[Chunk] = []
    for section in sections:
        for piece in split_text(section.text, size, overlap):
            chunks.append(Chunk(
                id=f"{document_id}::{len(chunks)}",
                text=piece,
                metadata=dict(section.metadata),
            ))
    return chunks


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into pieces of at most `size` characters, preferring to cut at
    paragraph breaks, then sentence ends, and only as a last resort mid-sentence.
    """
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= size:
        return [text] if text else []

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Look for the nicest place to cut inside the window.
            window = text[start:end]
            for separator in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(separator)
                if cut > size // 2:  # don't make silly tiny chunks
                    end = start + cut + len(separator)
                    break
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # step back by `overlap` characters
    return [p for p in pieces if p]
