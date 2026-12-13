"""All settings in one place. Every value can be overridden with an environment variable or a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")  # repo-level .env also works


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Prices in USD per 1M tokens (input, output). Source: Anthropic pricing table, Nov 2026.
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


# Claude is the default provider. LLM_PROVIDER=gemini switches the default models to Gemini; any call whose
# model name starts with "gemini" goes to Gemini either way (so evals can compare both).
LLM_PROVIDER = _env("LLM_PROVIDER", "claude").lower()
GEMINI_STRONG_MODEL = _env("GEMINI_STRONG_MODEL", "gemini-3.5-flash-lite")
GEMINI_FAST_MODEL = _env("GEMINI_FAST_MODEL", "gemini-3.1-flash-lite")


def default_model(claude_model: str, tier: str = "strong") -> str:
    if LLM_PROVIDER != "gemini":
        return claude_model
    return GEMINI_FAST_MODEL if tier == "fast" else GEMINI_STRONG_MODEL


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: Path(_env("KB_DB_PATH", str(ROOT / "data" / "kb.sqlite"))))
    sitemap_url: str = _env("KB_SITEMAP_URL", "https://support.brilliantdirectories.com/support/sitemap.xml")
    article_url_marker: str = "/support/solutions/articles/"

    # Polite crawling: few parallel requests, a pause between requests, a few retries.
    crawl_concurrency: int = int(_env("KB_CRAWL_CONCURRENCY", "2"))
    crawl_delay_s: float = float(_env("KB_CRAWL_DELAY_S", "1.0"))
    crawl_max_attempts: int = int(_env("KB_CRAWL_MAX_ATTEMPTS", "3"))
    user_agent: str = _env("KB_USER_AGENT", "AITechConsultant-KnowledgeBrain/0.1 (student capstone; polite crawler)")

    # Models (Claude is the center; choice is decided by evals, see EVALS.md).
    answer_model: str = _env("KB_ANSWER_MODEL", default_model("claude-opus-5-5"))
    answer_effort: str = _env("KB_ANSWER_EFFORT", "low")
    answer_prompt: str = _env("KB_ANSWER_PROMPT", "answer_v1")  # file in kb/prompts/, versioned
    vision_model: str = _env("KB_VISION_MODEL", default_model("claude-opus-5-5"))
    vision_concurrency: int = int(_env("KB_VISION_CONCURRENCY", "4"))
    embed_model: str = _env("KB_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

    # Retrieval
    top_k: int = int(_env("KB_TOP_K", "6"))
    min_relevance: float = float(_env("KB_MIN_RELEVANCE", "0.60"))
    chunk_chars: int = int(_env("KB_CHUNK_CHARS", "1200"))

    # API
    api_key: str = _env("KB_API_KEY", "")  # empty = no auth (local dev)
    daily_sync_enabled: bool = _env("KB_DAILY_SYNC", "false").lower() == "true"
    daily_sync_hour_utc: int = int(_env("KB_DAILY_SYNC_HOUR_UTC", "2"))


settings = Settings()

# "auto": call the model when the chosen provider's key is set, otherwise run offline (extractive answers, no vision).
# "offline": never call a model (tests, demos without a key). "on": always call the model.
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
    price_in, price_out = MODEL_PRICES.get(model, (0.0, 0.0))
    return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 6)
