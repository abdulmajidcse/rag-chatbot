"""
Test setup. The tests never call OpenRouter (no cost, no network, deterministic):

  * fake_embed: a tiny "bag of words" embedder. Each word is hashed into one of 512
    slots. Texts that share words get similar vectors. It's a crude stand-in for a
    real embedding model (it doesn't understand meaning, only shared words), but
    the rest of the pipeline (ChromaDB, cosine search, thresholds) runs for real.
  * fake_chat: returns canned LLM replies so we can check what the pipeline sends.
"""
import hashlib
import math
import os
import re
import tempfile

# Must be set BEFORE `app` is imported, because settings are read at import time.
os.environ["CHROMA_DIR"] = tempfile.mkdtemp(prefix="rag-test-chroma-")
os.environ["OPENROUTER_API_KEY"] = "test-key-not-real"
# Every embedder has its own score range; the fake one scores lower than the real one.
os.environ["RAG_MIN_SIMILARITY"] = "0.2"
# Admin endpoints need this key in tests (send ADMIN headers). Rate limits are set high so
# ordinary tests never hit them; test_security.py swaps in tight limits.
os.environ["ADMIN_API_KEY"] = "test-admin-key"
os.environ["RATE_LIMIT_PER_MINUTE"] = "10000"
os.environ["RATE_LIMIT_PER_DAY"] = "10000"
ADMIN = {"X-Admin-Key": "test-admin-key"}

import pytest  # noqa: E402

from app import embeddings, llm, openrouter, vector_store  # noqa: E402

DIMS = 512


def fake_embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vec = [0.0] * DIMS
        for word in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMS] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class FakeChat:
    """Records every call. Rewrite prompts get `rewrite_reply`; answers get `answer_reply`."""

    def __init__(self):
        self.calls: list[list[dict]] = []
        self.timeouts: list = []
        self.rewrite_reply = None  # None = echo the question back as the query
        self.answer_reply = "Sure! Happy to help."
        self.fail_rewrite = False  # simulate the model failing on the rewrite step
        self.fail_answer = False   # ...or on the answer step

    def __call__(self, messages, temperature=None, max_tokens=None, timeout=None):
        self.calls.append(messages)
        self.timeouts.append(timeout)
        return self._text(messages[0]["content"])

    def _text(self, prompt):
        is_rewrite = "Search query:" in prompt
        if (is_rewrite and self.fail_rewrite) or (not is_rewrite and self.fail_answer):
            raise openrouter.OpenRouterError("OpenRouter error (502): upstream down")
        if is_rewrite:
            if self.rewrite_reply is not None:
                return self.rewrite_reply
            return prompt.split("Latest customer message:")[1].split("\n")[0].strip()
        return self.answer_reply


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    chat = FakeChat()
    monkeypatch.setattr(llm, "chat", chat)
    return chat


@pytest.fixture
def indexed():
    """A vector DB filled from the real ./knowledge_base folder."""
    from app import ingest

    ingest.ingest_knowledge_base(reset=True)
    yield
    vector_store.reset()
