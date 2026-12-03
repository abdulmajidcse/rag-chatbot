"""
A guided tour of the RAG pipeline on REAL data, printing every intermediate step.

    python -m scripts.explain_rag
    python -m scripts.explain_rag "Can I pay with bKash?"

Read the output next to LEARN.md. Each step names the module that does it.
"""
import sys
import textwrap

from app import embeddings, llm, vector_store
from app.chunking import chunk_sections
from app.config import settings
from app.loaders import load_file
from app.prompts import build_answer_messages
from app.retriever import retrieve


def title(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def short(text: str, width: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How long does delivery to Sylhet take, and what does it cost?"

    # ------------------------------------------------------------------ 1
    title("STEP 1 · LOAD  (app/loaders.py)  file -> sections")
    path = settings.knowledge_base_dir / "shipping_policy.md"
    sections = load_file(path.name, path.read_bytes())
    print(f"{path.name} was split at its headings into {len(sections)} sections:")
    for s in sections:
        print(f"  - {s.metadata.get('section')}  ({len(s.text)} chars)")

    # ------------------------------------------------------------------ 2
    title("STEP 2 · CHUNK  (app/chunking.py)  sections -> chunks")
    chunks = chunk_sections(path.name, sections)
    print(f"chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap} -> {len(chunks)} chunks. The first one:")
    print(textwrap.indent(chunks[0].text, "    | "))

    # ------------------------------------------------------------------ 3
    title("STEP 3 · EMBED  (app/embeddings.py)  text -> vector")
    samples = [
        "How much is delivery to Sylhet?",
        "Outside Dhaka (all other districts): 130 BDT",
        "Our ceramic mugs are microwave safe.",
    ]
    vectors = embeddings.embed_texts(samples)
    print(f"Model: {settings.embedding_model}. Each text becomes {len(vectors[0])} numbers.")
    print(f"  '{samples[0]}'\n   -> [{', '.join(f'{x:.4f}' for x in vectors[0][:6])}, ...]")
    print("\nCosine similarity (1.0 = same meaning, ~0 = unrelated):")
    print(f"  question vs shipping fact : {embeddings.cosine_similarity(vectors[0], vectors[1]):.3f}"
          "   <- no shared words ('Sylhet' vs 'Outside Dhaka'), still close")
    print(f"  question vs mug fact      : {embeddings.cosine_similarity(vectors[0], vectors[2]):.3f}")

    # ------------------------------------------------------------------ 4
    title("STEP 4 · STORE  (app/vector_store.py)  what's in ChromaDB")
    for doc in vector_store.list_documents():
        print(f"  {doc['source']:<28} {doc['chunks']} chunks")
    print(f"  total: {vector_store.count()} chunks in collection '{settings.collection_name}' at {settings.chroma_dir}")
    if vector_store.count() == 0:
        print("\nThe DB is empty. Run `python -m scripts.ingest` first.")
        return

    # ------------------------------------------------------------------ 5
    title("STEP 5 · RETRIEVE  (app/retriever.py)  question -> top chunks")
    print(f"Customer asks: {question}")
    retrieval = retrieve(question)
    print(f"Rewritten search query: {retrieval.search_query}")
    if retrieval.off_topic:
        print("  -> OFF_TOPIC: not about the store, so no search. Nadia will politely decline.")
    for r in retrieval.used:
        print(f"  KEEP  {r.similarity:.3f}  {r.metadata.get('source')}: {short(r.text, 90)}")
    for r in retrieval.rejected:
        print(f"  DROP  {r.similarity:.3f}  {r.metadata.get('source')}: {short(r.text, 90)}  (< {settings.min_similarity})")

    # ------------------------------------------------------------------ 6
    title("STEP 6 · AUGMENT  (app/prompts.py)  build the prompt")
    history = [{"role": "user", "content": question}]
    messages = build_answer_messages(history, retrieval.used, off_topic=retrieval.off_topic)
    system = messages[0]["content"]
    marker = "THIS MESSAGE IS OFF-TOPIC" if retrieval.off_topic else "STORE INFORMATION:\n"
    print(f"System message: {len(system)} characters. Its end (the retrieved context):\n")
    print(textwrap.indent(system[system.index(marker):][:1200], "    | "))
    print(f"\n...followed by {len(messages) - 1} conversation message(s).")

    # ------------------------------------------------------------------ 7
    title(f"STEP 7 · GENERATE  (app/llm.py)  {settings.chat_model}")
    print(f"{settings.assistant_name}: {llm.chat(messages)}")


if __name__ == "__main__":
    main()
