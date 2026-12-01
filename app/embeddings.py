"""
embeddings.py — STEP 3 of ingestion: turn text into vectors.
=============================================================

WHAT IS AN EMBEDDING?
An embedding model reads a piece of text and outputs a fixed-length list of
numbers (a vector). text-embedding-3-small outputs 1536 numbers for ANY input:

    "How much is delivery to Sylhet?"   -> [0.012, -0.087, 0.031, ... 1536 numbers]
    "Outside Dhaka delivery: 130 BDT"   -> [0.015, -0.079, 0.040, ...]
    "Our mugs are microwave safe"       -> [-0.061, 0.022, -0.004, ...]

The model was trained so that texts with SIMILAR MEANING produce vectors that
point in a SIMILAR DIRECTION, even with no words in common ("Sylhet" vs
"Outside Dhaka"). That is the big upgrade over keyword search.

HOW DO WE MEASURE "SIMILAR DIRECTION"? Cosine similarity:

    cos(a, b) = (a · b) / (|a| * |b|)

    1.0 = same direction (same meaning), 0 = unrelated, -1 = opposite.

The vector database computes this for us (see vector_store.py), but the function
is written out below so you can see there's no magic.

RULE: questions and documents MUST be embedded by the same model. Vectors from
different models live in different "spaces" and can't be compared.
"""
from __future__ import annotations

import math

from . import openrouter
from .config import settings

BATCH_SIZE = 64  # send many texts per request: far faster than one by one


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts (used at ingestion time). Returns one vector per text, in order."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        data = openrouter.post("embeddings", {"model": settings.embedding_model, "input": batch})
        # The API returns items with an "index" field. Sort by it to keep the order.
        items = sorted(data["data"], key=lambda item: item["index"])
        vectors.extend(item["embedding"] for item in items)
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a single search question (used at question time)."""
    return embed_texts([text])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """For learning only: this is what the vector DB computes for every comparison."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
