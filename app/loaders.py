"""
loaders.py — STEP 1 of ingestion: turn a file into readable text sections.
============================================================================

A vector database can only search what you put in it, and an embedding model
only understands TEXT. So the first job is to get clean text out of each file.

We don't just dump the whole file as one string. We keep its natural STRUCTURE:

  * Markdown  -> one section per heading ("## Delivery charges")
  * JSON list -> one section per item (one product = one section)
  * CSV       -> one section per row
  * PDF / TXT -> one section per page / the whole text

Why? Retrieval works best when each piece of text is about ONE thing. A section
about "Delivery charges" is a much better search result than half a page that
mixes delivery charges, couriers and tracking.

Each section is labelled with where it came from (file name + heading). That label
goes into the text itself, so "## Delivery time" under "# Shipping Policy" becomes
"Shipping Policy > Delivery time: ...". The embedding then knows the context even
when the paragraph never says "shipping" itself.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".md", ".txt", ".json", ".csv", ".pdf"}


@dataclass
class Section:
    """A piece of a document that is about one topic."""

    text: str
    # Extra info stored next to the text in the vector DB. It isn't searched by
    # meaning, but you can show it to the user or filter on it.
    metadata: dict[str, Any] = field(default_factory=dict)


def load_file(filename: str, content: bytes) -> list[Section]:
    """Pick the right loader based on the file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Use one of: {sorted(SUPPORTED_EXTENSIONS)}")

    if suffix == ".pdf":
        return _load_pdf(content)

    text = content.decode("utf-8", errors="replace")
    if suffix == ".md":
        return _load_markdown(text)
    if suffix == ".json":
        return _load_json(text)
    if suffix == ".csv":
        return _load_csv(text)
    return [Section(text=text.strip())] if text.strip() else []


# --------------------------------------------------------------------------
# Markdown: split at headings, and prefix every section with its heading path
# --------------------------------------------------------------------------
def _load_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    title = ""  # the "# Title" of the document
    heading = ""  # the current "## Heading"
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            label = " > ".join(part for part in (title, heading) if part)
            sections.append(Section(
                text=f"{label}:\n{body}" if label else body,
                metadata={"section": label},
            ))
        lines.clear()

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            flush()  # a new heading ends the previous section
            level, name = len(match.group(1)), match.group(2).strip()
            if level == 1:
                title, heading = name, ""
            else:
                heading = name
        else:
            lines.append(line)
    flush()
    return sections


# --------------------------------------------------------------------------
# JSON: a list of records (like a product catalog) -> one section per record
# --------------------------------------------------------------------------
def _load_json(text: str) -> list[Section]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg} (line {exc.lineno})") from exc

    records = data if isinstance(data, list) else [data]
    sections = []
    for record in records:
        if isinstance(record, dict):
            sections.append(Section(text=_record_to_text(record), metadata=_simple_fields(record)))
        else:
            sections.append(Section(text=str(record)))
    return sections


def _record_to_text(record: dict[str, Any]) -> str:
    """
    Turn {"name": "Mug", "price_bdt": 1100, "in_stock": true}
    into  "Name: Mug\nPrice bdt: 1100\nIn stock: yes"

    Embedding models are trained on natural language, so readable "key: value"
    lines embed better than raw JSON with braces and quotes.
    """
    lines = []
    for key, value in record.items():
        label = key.replace("_", " ").capitalize()
        if isinstance(value, bool):
            value = "yes" if value else "no"
        elif isinstance(value, list):
            value = ", ".join(map(str, value))
        elif isinstance(value, dict):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"{label}: {value}")
    return "\n".join(lines)


def _simple_fields(record: dict[str, Any]) -> dict[str, Any]:
    """ChromaDB metadata values must be str/int/float/bool, so keep only those."""
    return {k: v for k, v in record.items() if isinstance(v, (str, int, float, bool)) and k != "description"}


# --------------------------------------------------------------------------
# CSV: one section per row, using the header row as labels
# --------------------------------------------------------------------------
def _load_csv(text: str) -> list[Section]:
    rows = csv.DictReader(io.StringIO(text))
    return [Section(text=_record_to_text(row), metadata=_simple_fields(row)) for row in rows]


# --------------------------------------------------------------------------
# PDF: one section per page
# --------------------------------------------------------------------------
def _load_pdf(content: bytes) -> list[Section]:
    from pypdf import PdfReader  # imported here so the app starts even without pypdf

    sections = []
    for number, page in enumerate(PdfReader(io.BytesIO(content)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(text=text, metadata={"page": number}))
    return sections
