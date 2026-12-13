"""Meeting-to-Scope settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")

MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Gemini list prices (Google AI pricing page, Dec 2026). On a free-tier key the real cost is 0.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Claude is the default provider. LLM_PROVIDER=gemini switches the default models to Gemini; any call whose
# model name starts with "gemini" goes to Gemini either way (so evals can compare both).
LLM_PROVIDER = _env("LLM_PROVIDER", "claude").lower()
GEMINI_STRONG_MODEL = _env("GEMINI_STRONG_MODEL", "gemini-3.5-flash-lite")
GEMINI_FAST_MODEL = _env("GEMINI_FAST_MODEL", "gemini-3.1-flash-lite")


def default_model(claude_model: str, tier: str = "strong") -> str:
    if LLM_PROVIDER != "gemini":
        return claude_model
    return GEMINI_FAST_MODEL if tier == "fast" else GEMINI_STRONG_MODEL


DB_PATH = Path(_env("SCOPE_DB_PATH", str(ROOT / "data" / "scope.sqlite")))
KB_URL = _env("KB_URL", "http://localhost:8001")
KB_API_KEY = _env("KB_API_KEY", "")
KB_TIMEOUT_S = float(_env("SCOPE_KB_TIMEOUT_S", "45"))

ANALYST_MODEL = _env("SCOPE_ANALYST_MODEL", default_model("claude-opus-5-5"))      # long transcripts, judgement
FEASIBILITY_MODEL = _env("SCOPE_FEASIBILITY_MODEL", default_model("claude-haiku-5-5", "fast"))  # many small classification calls
WRITER_MODEL = _env("SCOPE_WRITER_MODEL", default_model("claude-opus-5-5"))         # scope, estimate, proposal

SECTION_CHARS = int(_env("SCOPE_SECTION_CHARS", "6000"))  # long transcripts are split into sections this size
HOURLY_RATE = float(_env("SCOPE_HOURLY_RATE_INR", "1500"))
CURRENCY = _env("SCOPE_CURRENCY", "INR")
COMPANY_NAME = _env("SCOPE_COMPANY_NAME", "BrightPath Web Studio")

LLM_MODE = _env("LLM_MODE", "auto").lower()


def has_key(provider: str) -> bool:
    if provider == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def use_llm() -> bool:
    """True when agents should call a model; False means the rule-based offline fallbacks run instead."""
    if LLM_MODE == "offline":
        return False
    if LLM_MODE in ("on", "claude", "gemini"):
        return True
    return has_key(LLM_PROVIDER)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = MODEL_PRICES.get(model, (0.0, 0.0))
    return round((input_tokens * pin + output_tokens * pout) / 1_000_000, 6)
