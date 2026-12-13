"""Gemini as the second provider: routing, token counting, retries and error mapping, with a fake Gemini client."""

import asyncio
from types import SimpleNamespace

import pytest
from google.genai import errors

from kb import config, gemini, llm
from kb.answer import LLMAnswer


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    async def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def fake_response(parsed=None, text="", prompt=120, output=30, thoughts=10, finish="STOP"):
    return SimpleNamespace(
        parsed=parsed, text=text,
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=output, thoughts_token_count=thoughts),
        candidates=[SimpleNamespace(finish_reason=finish)])


@pytest.fixture
def fake_gemini(monkeypatch):
    def install(*outcomes):
        models = FakeModels(outcomes)
        monkeypatch.setattr(gemini, "_client", lambda: SimpleNamespace(aio=SimpleNamespace(models=models)))
        real_sleep = asyncio.sleep
        monkeypatch.setattr(gemini.asyncio, "sleep", lambda s: real_sleep(0))  # no real waiting in tests
        return models
    return install


ANSWER = LLMAnswer(status="answered", answer="Go to Finance > Invoices [1].", cited_sources=[1])


def test_gemini_model_names_route_to_gemini_and_count_thinking_tokens(fake_gemini):
    models = fake_gemini(fake_response(parsed=ANSWER))
    usage = llm.Usage(model="gemini-3.8-flash")
    out = asyncio.run(llm.structured("gemini-3.8-flash", "system", "question", LLMAnswer, usage))
    assert out == ANSWER
    assert models.calls[0]["model"] == "gemini-3.8-flash"
    assert models.calls[0]["config"].response_schema is LLMAnswer
    assert (usage.input_tokens, usage.output_tokens) == (120, 40)  # thinking tokens are billed as output
    assert usage.cost_usd > 0


def test_json_text_is_validated_when_sdk_leaves_parsed_empty(fake_gemini):
    fake_gemini(fake_response(parsed=None, text=ANSWER.model_dump_json()))
    out = asyncio.run(llm.structured("gemini-3.8-flash", "s", "q", LLMAnswer, llm.Usage(model="gemini-3.8-flash")))
    assert out == ANSWER


def test_blocked_or_malformed_output_returns_none_not_a_guess(fake_gemini):
    fake_gemini(fake_response(parsed=None, text="not json", finish="SAFETY"))
    assert asyncio.run(llm.structured("gemini-3.8-flash", "s", "q", LLMAnswer, llm.Usage(model="x"))) is None


def test_rate_limit_is_retried_then_succeeds(fake_gemini):
    models = fake_gemini(errors.ClientError(429, {"error": {"message": "quota"}}), fake_response(parsed=ANSWER))
    out = asyncio.run(llm.structured("gemini-3.8-flash", "s", "q", LLMAnswer, llm.Usage(model="x")))
    assert out == ANSWER and len(models.calls) == 2


def test_model_without_thinking_levels_is_retried_without_them(fake_gemini):
    models = fake_gemini(errors.ClientError(400, {"error": {"message": "thinking_level is not supported"}}),
                         fake_response(parsed=ANSWER))
    asyncio.run(llm.structured("gemini-3.1-flash-lite", "s", "q", LLMAnswer, llm.Usage(model="x")))
    assert models.calls[0]["config"].thinking_config is not None
    assert models.calls[1]["config"].thinking_config is None


def test_brief_overload_is_retried_then_succeeds(fake_gemini):
    models = fake_gemini(errors.ServerError(503, {"error": {"message": "overloaded"}}), fake_response(parsed=ANSWER))
    out = asyncio.run(llm.structured("gemini-3.8-flash", "s", "q", LLMAnswer, llm.Usage(model="x")))
    assert out == ANSWER and len(models.calls) == 2


def test_gemini_outage_becomes_model_unavailable(fake_gemini):
    overloaded = [errors.ServerError(503, {"error": {"message": "overloaded"}}) for _ in range(gemini.SERVER_RETRIES + 1)]
    models = fake_gemini(*overloaded)
    with pytest.raises(llm.ModelUnavailable):
        asyncio.run(llm.structured("gemini-3.8-flash", "s", "q", LLMAnswer, llm.Usage(model="x")))
    assert len(models.calls) == gemini.SERVER_RETRIES + 1


def test_image_is_sent_as_a_part_before_the_text(fake_gemini):
    models = fake_gemini(fake_response(parsed=ANSWER))
    asyncio.run(llm.structured("gemini-3.8-flash", "", "describe", LLMAnswer, llm.Usage(model="x"),
                               image=(b"\x89PNG fake", "image/png")))
    part, text = models.calls[0]["contents"]
    assert part.inline_data.mime_type == "image/png" and text == "describe"
    assert models.calls[0]["config"].system_instruction is None


def test_provider_switch_picks_default_models_and_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "claude")
    assert config.default_model("claude-opus-5-5") == "claude-opus-5-5"
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    assert config.default_model("claude-opus-5-5") == config.GEMINI_STRONG_MODEL
    assert config.default_model("claude-haiku-5-5", "fast") == config.GEMINI_FAST_MODEL

    monkeypatch.setattr(config, "LLM_MODE", "auto")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert config.use_llm() is False  # no Gemini key: offline fallbacks
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert config.use_llm() is True
    monkeypatch.setattr(config, "LLM_MODE", "offline")
    assert config.use_llm() is False
