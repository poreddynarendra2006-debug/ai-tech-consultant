"""Model calls with structured (schema-validated) output, and a usage record for cost per email.
Claude by default; model names starting with "gemini" go to Gemini (inbox/gemini.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from inbox import gemini
from inbox.config import cost_usd

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=1)
def client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(timeout=60.0, max_retries=2)


@dataclass
class Usage:
    calls: list[dict] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return round(sum(c["cost_usd"] for c in self.calls), 6)

    @property
    def models(self) -> list[str]:
        return [c["model"] for c in self.calls]


class ModelError(Exception):
    pass


async def structured(model: str, system: str, user: str, schema: type[T], usage: Usage, effort: str = "low",
                     max_tokens: int = 4000) -> T:
    if gemini.is_gemini(model):
        try:
            r = await gemini.generate(model, system, user, schema, max_tokens=max_tokens, effort=effort)
        except gemini.GeminiError as e:
            raise ModelError(str(e)) from e
        usage.calls.append({"model": model, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                            "cost_usd": cost_usd(model, r.input_tokens, r.output_tokens)})
        if r.parsed is None:
            raise ModelError(f"no structured output (finish_reason={r.finish_reason})")
        return r.parsed
    try:
        response = await client().messages.parse(
            model=model, max_tokens=max_tokens, system=system,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
    except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
        raise ModelError(f"{type(e).__name__}") from e
    u = response.usage
    usage.calls.append({"model": model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                        "cost_usd": cost_usd(model, u.input_tokens, u.output_tokens)})
    if response.parsed_output is None:
        raise ModelError(f"no structured output (stop_reason={response.stop_reason})")
    return response.parsed_output
