"""Gemini as the second provider for the Scope Builder agents: routing, per-agent cost, outage handling (fake client)."""

import asyncio

import pytest

from scoping import clients, gemini
from scoping.models import FeasibilityVerdict


def test_agents_route_gemini_models_and_record_cost_per_agent(monkeypatch):
    verdict = FeasibilityVerdict.model_construct()

    async def fake_generate(model, system, user, schema, **kw):
        assert schema is FeasibilityVerdict and kw["effort"] == "medium"
        return gemini.GeminiResult(parsed=verdict, input_tokens=300, output_tokens=40, finish_reason="STOP")
    monkeypatch.setattr(gemini, "generate", fake_generate)
    usage = clients.Usage()
    out = asyncio.run(clients.structured("feasibility", "gemini-3.1-flash-lite", "s", "u", FeasibilityVerdict, usage))
    assert out is verdict
    assert usage.calls[0]["agent"] == "feasibility" and usage.by_agent()["feasibility"] > 0


def test_gemini_outage_is_a_model_error_naming_the_agent(monkeypatch):
    async def down(*a, **k):
        raise gemini.GeminiError("ClientError 403")
    monkeypatch.setattr(gemini, "generate", down)
    with pytest.raises(clients.ModelError, match="analyst"):
        asyncio.run(clients.structured("analyst", "gemini-3.8-flash", "s", "u", FeasibilityVerdict, clients.Usage()))
