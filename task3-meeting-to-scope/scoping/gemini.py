"""Gemini adapter with the same contract as the Claude calls: system prompt + user text (+ optional image)
+ pydantic schema in, a validated object out, plus token counts for cost tracking.

Claude is the default provider. Gemini is the second provider, used when LLM_PROVIDER=gemini or when a model
name starts with "gemini". The same file is copied into each task's package so the three services stay independent.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Claude's effort levels map onto Gemini's thinking levels.
THINKING = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
RATE_LIMIT_RETRIES = 5  # free-tier keys hit 429 quickly; wait and retry instead of failing the request
SERVER_RETRIES = 3  # 500/503 "overloaded" errors are usually gone a few seconds later


class GeminiError(Exception):
    """The model could not be reached or kept refusing. Callers turn this into their own 'model down' error."""


@dataclass
class GeminiResult:
    parsed: BaseModel | None
    input_tokens: int
    output_tokens: int
    finish_reason: str


def api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def is_gemini(model: str) -> bool:
    return model.lower().startswith("gemini")


@lru_cache(maxsize=1)
def _client():
    from google import genai  # imported lazily so the Claude-only and offline paths never need it
    from google.genai import types

    return genai.Client(api_key=api_key(), http_options=types.HttpOptions(timeout=180_000))


async def generate(model: str, system: str, user: str, schema: type[T], *, max_tokens: int = 4000,
                   effort: str = "low", image: tuple[bytes, str] | None = None) -> GeminiResult:
    from google.genai import errors, types

    contents: list = [user]
    if image is not None:
        data, mime_type = image
        contents = [types.Part.from_bytes(data=data, mime_type=mime_type), user]

    thinking: types.ThinkingConfig | None = types.ThinkingConfig(thinking_level=THINKING.get(effort, "LOW"))
    attempt = 0
    while True:
        config = types.GenerateContentConfig(
            system_instruction=system or None, max_output_tokens=max_tokens, temperature=0.2,
            response_mime_type="application/json", response_schema=schema, thinking_config=thinking)
        try:
            response = await _client().aio.models.generate_content(model=model, contents=contents, config=config)
            break
        except errors.ClientError as e:
            if e.code == 429 and attempt < RATE_LIMIT_RETRIES:
                attempt += 1
                await asyncio.sleep(min(60, 5 * 2 ** (attempt - 1)))
                continue
            if e.code == 400 and thinking is not None and "think" in str(e).lower():
                thinking = None  # this model has no thinking levels: retry once without
                continue
            raise GeminiError(f"ClientError {e.code}") from e
        except errors.ServerError as e:
            if attempt < SERVER_RETRIES:
                attempt += 1
                await asyncio.sleep(3 * attempt)
                continue
            raise GeminiError(type(e).__name__) from e
        except errors.APIError as e:
            raise GeminiError(type(e).__name__) from e
        except Exception as e:  # network errors surface as httpx/aiohttp exceptions
            raise GeminiError(type(e).__name__) from e

    meta = response.usage_metadata
    input_tokens = (meta.prompt_token_count or 0) if meta else 0
    # Thinking tokens are billed as output, so they count towards cost.
    output_tokens = ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0
    finish = ""
    if response.candidates:
        finish = str(response.candidates[0].finish_reason or "").split(".")[-1]
    parsed = response.parsed if isinstance(response.parsed, schema) else None
    if parsed is None:
        try:  # some SDK versions leave .parsed empty; validate the raw JSON ourselves
            parsed = schema.model_validate_json(response.text or "")
        except Exception:
            parsed = None  # blocked, cut off or malformed: callers treat this as "no answer"
    return GeminiResult(parsed=parsed, input_tokens=input_tokens, output_tokens=output_tokens, finish_reason=finish)
