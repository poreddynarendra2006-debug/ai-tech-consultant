"""Typed client for the Knowledge Brain (Task 1). This is the only way the Inbox Agent learns product facts."""

from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel

from inbox import config


class KBSource(BaseModel):
    title: str
    url: str
    relevance: float


class KBAnswer(BaseModel):
    status: Literal["answered", "partial", "insufficient_evidence"]
    answer: str
    sources: list[KBSource]
    needs_human: bool
    escalation_id: int | None = None
    request_id: str | None = None


class KnowledgeUnavailable(Exception):
    """Task 1 is down, slow or returned an error. Callers must not invent an answer."""


async def ask(question: str, context: str | None = None, *, client: httpx.AsyncClient | None = None) -> KBAnswer:
    headers = {"X-API-Key": config.KB_API_KEY} if config.KB_API_KEY else {}
    payload = {"question": question[:2000], "context": (context or "")[:6000] or None}
    own = client is None
    http = client or httpx.AsyncClient(base_url=config.KB_URL, timeout=config.KB_TIMEOUT_S)
    try:
        resp = await http.post("/query", json=payload, headers=headers)
    except httpx.HTTPError as e:
        raise KnowledgeUnavailable(f"{type(e).__name__}: knowledge service unreachable") from e
    finally:
        if own:
            await http.aclose()
    if resp.status_code != 200:
        raise KnowledgeUnavailable(f"knowledge service returned HTTP {resp.status_code}")
    return KBAnswer.model_validate(resp.json())
