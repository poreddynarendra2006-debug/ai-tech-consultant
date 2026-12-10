"""External calls: the model (Claude by default, Gemini for "gemini*" model names) and the Knowledge Brain API (Task 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TypeVar

import anthropic
import httpx
from pydantic import BaseModel

from scoping import config, gemini

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    calls: list[dict] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return round(sum(c["cost_usd"] for c in self.calls), 6)

    def by_agent(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for c in self.calls:
            out[c["agent"]] = round(out.get(c["agent"], 0) + c["cost_usd"], 6)
        return out


class ModelError(Exception):
    pass


@lru_cache(maxsize=1)
def _claude() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(timeout=180.0, max_retries=2)


async def structured(agent: str, model: str, system: str, user: str, schema: type[T], usage: Usage,
                     effort: str = "medium", max_tokens: int = 16000) -> T:
    if gemini.is_gemini(model):
        try:
            r = await gemini.generate(model, system, user, schema, max_tokens=max_tokens, effort=effort)
        except gemini.GeminiError as e:
            raise ModelError(f"{agent}: {e}") from e
        usage.calls.append({"agent": agent, "model": model, "input_tokens": r.input_tokens,
                            "output_tokens": r.output_tokens,
                            "cost_usd": config.cost_usd(model, r.input_tokens, r.output_tokens)})
        if r.parsed is None:
            raise ModelError(f"{agent}: output did not match schema (finish_reason={r.finish_reason})")
        return r.parsed
    try:
        response = await _claude().messages.parse(
            model=model, max_tokens=max_tokens, system=system, output_config={"effort": effort},
            messages=[{"role": "user", "content": user}], output_format=schema,
        )
    except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
        raise ModelError(f"{agent}: {type(e).__name__}") from e
    u = response.usage
    usage.calls.append({"agent": agent, "model": model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                        "cost_usd": config.cost_usd(model, u.input_tokens, u.output_tokens)})
    parsed = getattr(response, "parsed_output", None)
    if parsed is None:
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            parsed = schema.model_validate_json(text)
        except Exception as e:
            raise ModelError(f"{agent}: output did not match schema (stop_reason={response.stop_reason})") from e
    return parsed


class KnowledgeUnavailable(Exception):
    pass


async def ask_kb(question: str) -> dict:
    headers = {"X-API-Key": config.KB_API_KEY} if config.KB_API_KEY else {}
    try:
        async with httpx.AsyncClient(base_url=config.KB_URL, timeout=config.KB_TIMEOUT_S) as http:
            resp = await http.post("/query", json={"question": question[:2000], "escalate": False}, headers=headers)
    except httpx.HTTPError as e:
        raise KnowledgeUnavailable(type(e).__name__) from e
    if resp.status_code != 200:
        raise KnowledgeUnavailable(f"HTTP {resp.status_code}")
    return resp.json()
