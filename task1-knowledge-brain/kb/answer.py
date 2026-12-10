"""RAG answering: retrieve evidence -> relevance gate -> Claude writes a cited answer -> validate -> escalate if needed."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from functools import lru_cache
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from kb import escalations
from kb.config import ROOT, settings, use_claude
from kb.db import connect, now
from kb.llm import Usage, client
from kb.retrieval.search import Hit, search
from kb.schemas import ImageRef, QueryRequest, QueryResponse, Source, UsageInfo

NOT_FOUND = "I couldn't find this in the knowledge base. I've passed the question to a support expert."


class KnowledgeServiceError(Exception):
    """Raised when the answer model is unreachable. The API turns this into HTTP 503, never a made-up answer."""


class LLMAnswer(BaseModel):
    status: Literal["answered", "partial", "insufficient_evidence"]
    answer: str = Field(description="The answer for the customer, with [n] citations")
    cited_sources: list[int] = Field(description="Numbers of the sources actually used")


@lru_cache(maxsize=8)
def load_prompt(version: str) -> str:
    return (ROOT / "kb" / "prompts" / f"{version}.md").read_text(encoding="utf-8")


def _evidence_block(hits: list[Hit]) -> str:
    parts = []
    for n, h in enumerate(hits, start=1):
        parts.append(f'<source id="{n}" title="{h.title}" url="{h.url}">\n{h.text}\n</source>')
    return "\n".join(parts)


async def answer_question(req: QueryRequest) -> QueryResponse:
    started = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]
    model = req.model or settings.answer_model
    usage = Usage(model=model)

    hits = await asyncio.to_thread(search, req.question, req.top_k, req.mode)
    relevant = [h for h in hits if h.similarity >= settings.min_relevance]

    if not relevant:
        # Nothing close enough: don't pay for a model call, and don't let the model guess.
        status, text, cited = "insufficient_evidence", NOT_FOUND, []
        reason = f"no passage above relevance {settings.min_relevance} (best {hits[0].similarity if hits else 0})"
    else:
        result = await _ask_claude(req, relevant, model, usage)
        cited = [relevant[i - 1] for i in dict.fromkeys(result.cited_sources) if 1 <= i <= len(relevant)]
        status, text = result.status, result.answer
        if status == "answered" and not cited:
            status = "partial"  # an uncited answer is not a supported answer
        reason = f"model judged evidence {status}"

    needs_human = status != "answered"
    escalation_id = None
    if needs_human and req.escalate:
        evidence = [{"title": h.title, "url": h.url, "relevance": h.similarity} for h in hits[:3]]
        escalation_id = await asyncio.to_thread(escalations.create, req.question, reason, evidence)
        if status == "insufficient_evidence":
            text = NOT_FOUND

    latency_ms = int((time.perf_counter() - started) * 1000)
    response = QueryResponse(
        request_id=request_id,
        status=status,
        answer=text,
        sources=[Source(article_id=h.article_id, title=h.title, url=h.url, heading=h.heading,
                        snippet=h.text[:300], relevance=h.similarity) for h in cited],
        images=_images_for(cited),
        needs_human=needs_human,
        escalation_id=escalation_id,
        latency_ms=latency_ms,
        usage=UsageInfo(model=usage.model if (usage.input_tokens or usage.model == OFFLINE_MODEL) else None, input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens, cost_usd=usage.cost_usd),
        prompt_version=settings.answer_prompt,
        retrieval_mode=req.mode,
    )
    _log(req.question, response)
    return response


OFFLINE_MODEL = "offline-extractive"


def _offline_answer(hits: list[Hit]) -> LLMAnswer:
    """No-key fallback: quote the best passage instead of writing an answer. Clearly labelled, never invented."""
    top = hits[0]
    lines = [ln for ln in top.text.split("\n")[1:] if ln.strip() and not ln.startswith("[Screenshot")]
    excerpt = " ".join(lines)[:600].rsplit(". ", 1)[0] + "."
    status = "answered" if top.similarity >= 0.70 else "partial"
    return LLMAnswer(status=status, answer=f"(Offline mode: quoting the most relevant article) {excerpt} [1]",
                     cited_sources=[1])


async def _ask_claude(req: QueryRequest, hits: list[Hit], model: str, usage: Usage) -> LLMAnswer:
    if not use_claude():
        usage.model = OFFLINE_MODEL
        return _offline_answer(hits)
    user =f"<sources>\n{_evidence_block(hits)}\n</sources>\n"
    if req.context:
        user += f"<customer_context>\n{req.context}\n</customer_context>\n"
    user += f"<question>{req.question}</question>"
    try:
        response = await client().messages.parse(
            model=model,
            max_tokens=4000,
            system=load_prompt(settings.answer_prompt),
            output_config={"effort": settings.answer_effort},
            messages=[{"role": "user", "content": user}],
            output_format=LLMAnswer,
        )
    except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
        raise KnowledgeServiceError(f"answer model unavailable: {type(e).__name__}") from e
    usage.add(response)
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return LLMAnswer(status="insufficient_evidence", answer="", cited_sources=[])
    return response.parsed_output


def _images_for(hits: list[Hit]) -> list[ImageRef]:
    ids = [i for h in hits for i in h.image_ids]
    if not ids:
        return []
    urls = {h.article_id: h.url for h in hits}
    with connect() as conn:
        rows = conn.execute(
            f"SELECT id, article_id, url, description FROM images WHERE id IN ({','.join('?' * len(ids))}) "
            "AND description IS NOT NULL", ids).fetchall()
    return [ImageRef(url=r["url"], description=r["description"], article_url=urls.get(r["article_id"], "")) for r in rows]


def _log(question: str, r: QueryResponse) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO query_log(request_id, question, status, model, latency_ms, input_tokens, output_tokens, cost_usd, created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (r.request_id, question, r.status, r.usage.model, r.latency_ms, r.usage.input_tokens,
             r.usage.output_tokens, r.usage.cost_usd, now()),
        )


def to_json(r: QueryResponse) -> str:
    return json.dumps(r.model_dump(), indent=2)
