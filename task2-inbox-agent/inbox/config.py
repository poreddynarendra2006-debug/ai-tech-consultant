"""Inbox Agent settings. Override with environment variables or the repo-level .env file."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")

MODEL_PRICES: dict[str, tuple[float, float]] = {  # USD per 1M tokens (input, output)
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DB_PATH = Path(_env("INBOX_DB_PATH", str(ROOT / "data" / "inbox.sqlite")))
KB_URL = _env("KB_URL", "http://localhost:8001")
KB_API_KEY = _env("KB_API_KEY", "")
KB_TIMEOUT_S = float(_env("INBOX_KB_TIMEOUT_S", "45"))

CLASSIFY_MODEL = _env("INBOX_CLASSIFY_MODEL", "claude-haiku-5-5")
DRAFT_MODEL = _env("INBOX_DRAFT_MODEL", "claude-opus-5-5")
LEARN_MODEL = _env("INBOX_LEARN_MODEL", "claude-opus-5-5")

AUTONOMY_STREAK = int(_env("INBOX_AUTONOMY_STREAK", "20"))
# Kinds of email that never go out without a human, whatever the streak says.
NEVER_AUTONOMOUS = {"refund_cancellation", "complaint", "quote_request", "project_request"}
COMPANY_NAME = _env("INBOX_COMPANY_NAME", "BrightPath Web Studio")
SIGNATURE = _env("INBOX_SIGNATURE", "Best regards,\nThe BrightPath Support Team")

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
