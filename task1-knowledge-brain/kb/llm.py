"""One structured model call for the Knowledge Brain (Claude by default, Gemini for "gemini*" model names),
plus a small usage record so every call reports tokens, cost and latency."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from kb import gemini
from kb.config import cost_usd

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=1)
def client() -> anthropic.AsyncAnthropic:
    # Credentials come from ANTHROPIC_API_KEY (or an `ant auth login` profile). SDK retries 429/5xx twice.
    return anthropic.AsyncAnthropic(timeout=60.0, max_retries=2)


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)

    def add(self, response: object) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.input_tokens += (usage.input_tokens or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            self.output_tokens += usage.output_tokens or 0


class ModelUnavailable(Exception):
    """The model could not be reached. Callers decide what that means (503 for answers, skip for images)."""


async def structured(model: str, system: str, user: str, schema: type[T], usage: Usage, *, max_tokens: int = 4000,
                     effort: str = "low", image: tuple[bytes, str] | None = None) -> T | None:
    """Returns the validated object, or None when the model refused or its output did not fit the schema."""
    if gemini.is_gemini(model):
        try:
            r = await gemini.generate(model, system, user, schema, max_tokens=max_tokens, effort=effort, image=image)
        except gemini.GeminiError as e:
            raise ModelUnavailable(str(e)) from e
        usage.input_tokens += r.input_tokens
        usage.output_tokens += r.output_tokens
        return r.parsed

    content: str | list[dict] = user
    if image is not None:
        data, media_type = image
        content = [{"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                "data": base64.standard_b64encode(data).decode()}},
                   {"type": "text", "text": user}]
    kwargs = {"system": system} if system else {}
    try:
        response = await client().messages.parse(
            model=model, max_tokens=max_tokens, output_config={"effort": effort},
            messages=[{"role": "user", "content": content}], output_format=schema, **kwargs)
    except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
        raise ModelUnavailable(type(e).__name__) from e
    usage.add(response)
    if response.stop_reason == "refusal":
        return None
    return response.parsed_output
