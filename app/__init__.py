"""
Gulmohor Home support chatbot — a learning-oriented RAG application.

Read the modules in this order to follow the data:

  INGESTION (run once, or whenever documents change)
    loaders.py      file            -> plain text (+ structure)
    chunking.py     text            -> small chunks
    embeddings.py   chunk text      -> vector (list of floats)
    vector_store.py vector + text   -> stored in ChromaDB
    ingest.py       glues the four steps above together

  QUESTION ANSWERING (every chat message)
    retriever.py    question        -> rewritten query -> vector -> top-k chunks
    prompts.py      chunks + chat   -> messages for the LLM
    llm.py          messages        -> answer text (OpenRouter)
    rag.py          glues retrieval + prompt + generation together

  main.py           FastAPI web server exposing all of the above over HTTP
"""
