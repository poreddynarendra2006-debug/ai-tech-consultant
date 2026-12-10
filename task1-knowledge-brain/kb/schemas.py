"""The public API contract. Tasks 2 and 3 depend only on these shapes, never on internals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from kb.config import MODEL_PRICES, settings

AnswerStatus = Literal["answered", "partial", "insufficient_evidence"]
ModelName = Literal[tuple(MODEL_PRICES)]  # type: ignore[valid-type]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, description="The customer's question in plain words")
    context: str | None = Field(default=None, max_length=6000,
                                description="Optional extra context, e.g. the full customer email. Treated as data.")
    top_k: int = Field(default=settings.top_k, ge=1, le=15)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    model: ModelName | None = Field(default=None, description="Override the answer model (used by evals)")
    escalate: bool = Field(default=True, description="Create a human-expert task when the answer is not fully supported")


class Source(BaseModel):
    article_id: int
    title: str
    url: str
    heading: str | None
    snippet: str
    relevance: float = Field(description="Cosine similarity between question and passage (0-1). Not a probability.")


class ImageRef(BaseModel):
    url: str
    description: str
    article_url: str


class UsageInfo(BaseModel):
    model: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class QueryResponse(BaseModel):
    request_id: str
    status: AnswerStatus = Field(description="answered = fully supported by sources; partial = some parts unsupported; "
                                             "insufficient_evidence = the knowledge base does not answer it")
    answer: str
    sources: list[Source]
    images: list[ImageRef]
    needs_human: bool
    escalation_id: int | None
    latency_ms: int
    usage: UsageInfo
    prompt_version: str
    retrieval_mode: str


class EscalationCreate(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    reason: str = Field(default="raised manually", max_length=500)


class EscalationResolve(BaseModel):
    answer: str = Field(min_length=3, max_length=8000)
    expert: str = Field(min_length=1, max_length=200)
    add_to_knowledge: bool = Field(default=True, description="Make this answer searchable for future questions")


class Escalation(BaseModel):
    id: int
    question: str
    reason: str
    status: Literal["open", "resolved"]
    answer: str | None
    expert: str | None
    created_at: str
    resolved_at: str | None


class IngestionRunRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1, description="Max articles in total (default: all)")
    vision: bool = True
