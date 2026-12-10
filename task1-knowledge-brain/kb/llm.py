"""Shared Claude client plus a small usage record, so every call reports tokens, cost and latency."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import anthropic

from kb.config import cost_usd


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
