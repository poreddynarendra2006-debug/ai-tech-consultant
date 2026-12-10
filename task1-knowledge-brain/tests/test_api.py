import dataclasses

import numpy as np
import pytest
from fastapi.testclient import TestClient

import kb.answer
from kb.answer import KnowledgeServiceError, LLMAnswer
from kb.api import app
from kb.db import connect
from kb.retrieval.chunker import Chunk
from kb.retrieval.search import search
from kb.store import mark_removed, replace_chunks, upsert_article
from tests.conftest import fake_vector

REFUND_TEXT = "Refunds > How refunds work\nTo refund a member go to Finance then Invoices and click Refund."


def add_article(article_id: int, title: str, text: str) -> None:
    with connect() as conn:
        upsert_article(conn, article_id=article_id, url=f"https://help/{article_id}", title=title, category="Billing",
                       folder=None, lastmod="x", content_hash="h", body_text=text)
        replace_chunks(conn, article_id, [Chunk(0, None, text)], np.vstack([fake_vector(text)]), {})


@pytest.fixture
def api(monkeypatch):
    # Fake bag-of-words vectors score lower than real embeddings, so use a lower relevance gate here.
    monkeypatch.setattr(kb.answer, "settings", dataclasses.replace(kb.answer.settings, min_relevance=0.3))
    return TestClient(app)


def fake_claude(status="answered", cited=(1,)):
    async def _ask(req, hits, model, usage):
        usage.input_tokens, usage.output_tokens = 1000, 100
        return LLMAnswer(status=status, answer="Go to Finance > Invoices and click Refund [1].", cited_sources=list(cited))
    return _ask


def test_search_finds_article_and_forgets_removed_one():
    add_article(1, "How refunds work", REFUND_TEXT)
    assert search("how do I refund a member invoice")[0].article_id == 1
    with connect() as conn:
        mark_removed(conn, 1)
    assert search("how do I refund a member invoice") == []


def test_query_answers_with_citations(api, monkeypatch):
    add_article(1, "How refunds work", REFUND_TEXT)
    monkeypatch.setattr(kb.answer, "_ask_claude", fake_claude())
    r = api.post("/query", json={"question": "How do I refund a member invoice?"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["needs_human"] is False
    assert body["sources"][0]["url"] == "https://help/1"
    assert body["usage"]["cost_usd"] > 0


def test_uncited_answer_is_downgraded_and_escalated(api, monkeypatch):
    add_article(1, "How refunds work", REFUND_TEXT)
    monkeypatch.setattr(kb.answer, "_ask_claude", fake_claude(cited=()))
    body = api.post("/query", json={"question": "How do I refund a member invoice?"}).json()
    assert body["status"] == "partial" and body["escalation_id"] is not None


def test_unknown_question_escalates_and_expert_answer_becomes_knowledge(api, monkeypatch):
    add_article(1, "How refunds work", REFUND_TEXT)
    monkeypatch.setattr(kb.answer, "_ask_claude", fake_claude())
    question = "Does the zebra migration plugin support penguins?"
    body = api.post("/query", json={"question": question}).json()
    assert body["status"] == "insufficient_evidence" and body["usage"]["model"] is None  # no model call spent
    task_id = body["escalation_id"]
    # Asking again must not create a duplicate task.
    assert api.post("/query", json={"question": question}).json()["escalation_id"] == task_id

    r = api.post(f"/escalations/{task_id}/resolve", json={"answer": "Zebra migration plugin supports penguins.", "expert": "Asha"})
    assert r.status_code == 200 and r.json()["status"] == "resolved"
    again = api.post("/query", json={"question": question}).json()
    assert again["status"] == "answered"
    assert again["sources"][0]["url"].startswith("expert://")


def test_model_outage_returns_503_not_a_guess(api, monkeypatch):
    add_article(1, "How refunds work", REFUND_TEXT)

    async def down(*a, **k):
        raise KnowledgeServiceError("answer model unavailable")
    monkeypatch.setattr(kb.answer, "_ask_claude", down)
    r = api.post("/query", json={"question": "How do I refund a member invoice?"})
    assert r.status_code == 503


def test_input_validation(api):
    assert api.post("/query", json={"question": ""}).status_code == 422
    assert api.post("/query", json={"question": "ok question", "top_k": 99}).status_code == 422
    assert api.post("/escalations/999/resolve", json={"answer": "abc", "expert": "x"}).status_code == 404
