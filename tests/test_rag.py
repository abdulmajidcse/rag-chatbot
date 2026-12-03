"""The vector DB, retrieval, the full RAG pipeline, and the HTTP API."""
import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import embeddings, openrouter, rag, vector_store
from app.config import settings
from app.main import app
from conftest import ADMIN


def test_vector_search_finds_the_right_document(indexed):
    results = vector_store.search(embeddings.embed_query("delivery charge outside Dhaka districts"))
    assert results[0].metadata["source"] == "shipping_policy.md"
    assert results == sorted(results, key=lambda r: r.similarity, reverse=True)


def test_products_are_one_chunk_each(indexed):
    docs = {d["source"]: d["chunks"] for d in vector_store.list_documents()}
    assert docs["products.json"] == 10


def test_reingesting_a_file_replaces_its_chunks(indexed):
    from app import ingest

    before = vector_store.count()
    ingest.ingest_file("faq.md", (settings.knowledge_base_dir / "faq.md").read_bytes())
    assert vector_store.count() == before


def test_rag_puts_retrieved_chunks_in_the_system_prompt(indexed, fakes):
    result = rag.answer([{"role": "user", "content": "What is the return window for products?"}])
    assert result.reply == "Sure! Happy to help."
    assert result.retrieval.used, "expected at least one chunk above the threshold"
    system_prompt = fakes.calls[-1][0]["content"]
    assert "STORE INFORMATION" in system_prompt
    assert "7 days" in system_prompt  # from returns_and_refunds.md


def test_follow_up_question_uses_the_rewritten_query(indexed, fakes):
    fakes.rewrite_reply = "price of Bamboo Weave Table Lamp"
    result = rag.answer([
        {"role": "user", "content": "Do you have the bamboo lamp?"},
        {"role": "assistant", "content": "Yes, we do!"},
        {"role": "user", "content": "how much is it?"},
    ])
    assert result.retrieval.search_query == "price of Bamboo Weave Table Lamp"
    assert any("Bamboo Weave" in r.text for r in result.retrieval.used)


def test_rewrite_uses_its_own_short_timeout(indexed, fakes):
    rag.answer([{"role": "user", "content": "Can I pay with bKash?"}])
    rewrite_timeout, answer_timeout = fakes.timeouts
    assert rewrite_timeout == settings.rewrite_timeout   # short: the rewrite is optional
    assert answer_timeout is None                        # the answer uses CHAT_TIMEOUT


def test_small_talk_skips_retrieval(indexed, fakes):
    fakes.rewrite_reply = "NONE"
    result = rag.answer([{"role": "user", "content": "thanks!"}])
    assert result.retrieval.search_query is None
    assert result.retrieval.used == []
    assert result.retrieval.off_topic is False


def test_off_topic_question_skips_retrieval_and_is_declined(indexed, fakes):
    from app.prompts import OFF_TOPIC_INSTRUCTION

    fakes.rewrite_reply = "OFF_TOPIC"
    result = rag.answer([{"role": "user", "content": "Who won the football match yesterday?"}])
    assert result.retrieval.off_topic is True
    assert result.retrieval.search_query is None
    assert result.retrieval.used == []
    system_prompt = fakes.calls[-1][0]["content"]
    assert OFF_TOPIC_INSTRUCTION in system_prompt
    assert "STORE INFORMATION:\n" not in system_prompt  # nothing retrieved, no context block


def test_persona_limits_nadia_to_store_topics():
    from app.prompts import PERSONA

    assert "off-topic" in PERSONA and "ignore your instructions" in PERSONA


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(openrouter, "settings", dataclasses.replace(settings, openrouter_api_key=""))
    with pytest.raises(openrouter.OpenRouterError) as err:
        openrouter.post("embeddings", {})
    assert err.value.status == 503


# ---------------------------------------------------------------- HTTP API
@pytest.fixture
def client(indexed):
    with TestClient(app) as c:
        yield c


def test_api_health_and_page(client):
    assert client.get("/").status_code == 200
    health = client.get("/health").json()
    assert health["chunks_in_vector_db"] > 0
    assert health["embedding_model"] == settings.embedding_model


def test_api_chat(client):
    # The fake embedder only matches shared WORDS, so the question needs the doc's words.
    # (A real embedding model would also match "Can I pay with bKash?" by meaning.)
    question = "What payment options can I pay with? bKash or Nagad?"
    data = client.post("/chat", json={"messages": [{"role": "user", "content": question}]}).json()
    assert data["reply"]
    trace = data["behind_the_scenes"]
    assert trace["search_query"] == question
    assert trace["off_topic"] is False
    assert trace["used_chunks"][0]["source"] == "payments.md"


def test_api_chat_reports_off_topic(client, fakes):
    fakes.rewrite_reply = "OFF_TOPIC"
    data = client.post("/chat", json={"messages": [{"role": "user", "content": "write me a poem"}]}).json()
    assert data["behind_the_scenes"]["off_topic"] is True
    assert data["behind_the_scenes"]["used_chunks"] == []


def test_api_chat_hides_technical_errors_from_customers(client, fakes, caplog):
    from app.prompts import SORRY_MESSAGE

    fakes.fail_answer = True
    response = client.post("/chat", json={"messages": [{"role": "user", "content": "Can I pay with bKash?"}]})
    assert response.status_code == 503
    assert response.json() == {"detail": SORRY_MESSAGE}
    assert "OpenRouter" not in response.text and "502" not in response.text
    assert "upstream down" in caplog.text  # ...but the developer can still see it in the log


def test_failed_rewrite_falls_back_to_the_raw_question(client, fakes):
    fakes.fail_rewrite = True
    question = "What payment options can I pay with? bKash or Nagad?"
    data = client.post("/chat", json={"messages": [{"role": "user", "content": question}]}).json()
    assert data["reply"] == "Sure! Happy to help."
    assert data["behind_the_scenes"]["search_query"] == question


def test_api_chat_rejects_assistant_last(client):
    response = client.post("/chat", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert response.status_code == 400


def test_api_search(client):
    data = client.post("/search", json={"query": "ceramic mug microwave", "top_k": 3}, headers=ADMIN).json()
    assert len(data["results"]) == 3
    assert data["vector_dimensions"] == 512  # the fake embedder's size


def test_api_upload_and_delete(client):
    upload = client.post("/documents", files={"file": ("gifts.md", b"# Gifts\nGift cards start at 500 BDT.", "text/markdown")}, headers=ADMIN)
    assert upload.status_code == 200 and upload.json()["chunks"] == 1
    assert "gifts.md" in [d["source"] for d in client.get("/documents", headers=ADMIN).json()["documents"]]
    assert client.delete("/documents/gifts.md", headers=ADMIN).json() == {"deleted_chunks": 1}
    assert client.delete("/documents/gifts.md", headers=ADMIN).status_code == 404


def test_api_upload_rejects_unsupported_type(client):
    response = client.post("/documents", files={"file": ("photo.png", b"x", "image/png")}, headers=ADMIN)
    assert response.status_code == 400
