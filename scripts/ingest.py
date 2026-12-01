"""
Index the ./knowledge_base folder into ChromaDB.

    python -m scripts.ingest            # add/update every file
    python -m scripts.ingest --reset    # wipe the vector DB first, then index

Run this after editing files in ./knowledge_base, or after changing
EMBEDDING_MODEL / CHUNK_SIZE / CHUNK_OVERLAP in .env (use --reset then).
"""
import argparse

from app import ingest, vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete the collection before indexing")
    args = parser.parse_args()

    reports = ingest.ingest_knowledge_base(reset=args.reset)
    for r in reports:
        print(f"  {r.source:<28} {r.sections:>3} sections -> {r.chunks:>3} chunks")
    print(f"Done. The vector DB now holds {vector_store.count()} chunks.")


if __name__ == "__main__":
    main()
