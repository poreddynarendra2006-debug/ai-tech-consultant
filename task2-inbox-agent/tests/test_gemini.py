"""Gemini as the second provider for the Inbox Agent: routing, cost tracking and outage handling (fake client)."""

import asyncio

import pytest

from inbox import gemini, llm
from inbox.agent import Classification

CLS = Classification(category="how_to", risk="low", urgency="normal", summary="How to refund",
                     product_question="How do I refund a member?", suspicious_instructions=False)


def test_gemini_model_is_routed_to_gemini_and_costed(monkeypatch):
    seen = {}

    async def fake_generate(model, system, user, schema, **kw):
        seen.update(model=model, schema=schema)
        return gemini.GeminiResult(parsed=CLS, input_tokens=200, output_tokens=50, finish_reason="STOP")
    monkeypatch.setattr(gemini, "generate", fake_generate)
    usage = llm.Usage()
    out = asyncio.run(llm.structured("gemini-3.1-flash-lite", "classify", "email", Classification, usage))
    assert out == CLS and seen == {"model": "gemini-3.1-flash-lite", "schema": Classification}
    assert usage.models == ["gemini-3.1-flash-lite"] and usage.cost_usd > 0


def test_gemini_problems_become_model_errors(monkeypatch):
    async def empty(*a, **k):
        return gemini.GeminiResult(parsed=None, input_tokens=10, output_tokens=0, finish_reason="SAFETY")

    async def down(*a, **k):
        raise gemini.GeminiError("ServerError")
    for fake in (empty, down):
        monkeypatch.setattr(gemini, "generate", fake)
        with pytest.raises(llm.ModelError):
            asyncio.run(llm.structured("gemini-3.8-flash", "s", "u", Classification, llm.Usage()))
