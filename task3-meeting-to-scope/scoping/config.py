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
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DB_PATH = Path(_env("SCOPE_DB_PATH", str(ROOT / "data" / "scope.sqlite")))
KB_URL = _env("KB_URL", "http://localhost:8001")
KB_API_KEY = _env("KB_API_KEY", "")
KB_TIMEOUT_S = float(_env("SCOPE_KB_TIMEOUT_S", "45"))

ANALYST_MODEL = _env("SCOPE_ANALYST_MODEL", "claude-opus-5-5")      # long transcripts, judgement
FEASIBILITY_MODEL = _env("SCOPE_FEASIBILITY_MODEL", "claude-haiku-5-5")  # many small classification calls
WRITER_MODEL = _env("SCOPE_WRITER_MODEL", "claude-opus-5-5")         # scope, estimate, proposal

SECTION_CHARS = int(_env("SCOPE_SECTION_CHARS", "6000"))  # long transcripts are split into sections this size
HOURLY_RATE = float(_env("SCOPE_HOURLY_RATE_INR", "1500"))
CURRENCY = _env("SCOPE_CURRENCY", "INR")
COMPANY_NAME = _env("SCOPE_COMPANY_NAME", "BrightPath Web Studio")

LLM_MODE = _env("LLM_MODE", "auto").lower()


def use_claude() -> bool:
    if LLM_MODE == "offline":
        return False
    if LLM_MODE == "claude":
        return True
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = MODEL_PRICES.get(model, (0.0, 0.0))
    return round((input_tokens * pin + output_tokens * pout) / 1_000_000, 6)
