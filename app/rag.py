"""
rag.py — the whole question-answering pipeline in one function.
================================================================

    customer message + chat history
            |
            v
     [ RETRIEVE ]   retriever.retrieve()      find relevant chunks in ChromaDB
            |
            v
     [ AUGMENT ]    prompts.build_answer_messages()   paste them into the prompt
            |
            v
     [ GENERATE ]   llm.chat()                the LLM writes the reply
            |
            v
     reply + the chunks it was based on (so we can show sources)

If you only read one file to understand RAG, read this one, then follow each call.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import llm
from .config import settings
from .prompts import build_answer_messages
from .retriever import Retrieval, retrieve


@dataclass
class Answer:
    reply: str
    retrieval: Retrieval


def answer(messages: list[dict[str, str]]) -> Answer:
    """`messages` is the conversation so far; the last one is the customer's new message."""
    history = messages[-settings.history_turns:]  # the model only needs recent turns
    question = history[-1]["content"]
    earlier = history[:-1]

    retrieval = retrieve(question, earlier)                           # R
    prompt_messages = build_answer_messages(history, retrieval.used,  # A
                                            off_topic=retrieval.off_topic)
    reply = llm.chat(prompt_messages)                                 # G

    return Answer(reply=reply, retrieval=retrieval)
