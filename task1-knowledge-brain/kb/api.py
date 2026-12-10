"""Knowledge Brain HTTP API. Run: uvicorn kb.api:app --port 8001   Docs: http://localhost:8001/docs"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse

from kb import escalations
from kb.answer import KnowledgeServiceError, answer_question
from kb.cli import status as kb_status
from kb.config import LLM_PROVIDER, ROOT, settings, use_llm
from kb.db import connect, init_db
from kb.ingestion.pipeline import run_ingestion
from kb.retrieval.search import warmup
from kb.schemas import (Escalation, EscalationCreate, EscalationResolve, IngestionRunRequest, QueryRequest,
                        QueryResponse)

log = logging.getLogger("kb.api")
_ingestion_task: asyncio.Task | None = None


async def _daily_sync_loop() -> None:
    """Check the sitemap once a day at the configured UTC hour; only changed pages are processed."""
    while True:
        now = datetime.now(UTC)
        next_run = now.replace(hour=settings.daily_sync_hour_utc, minute=0, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        await asyncio.sleep((next_run - now).total_seconds())
        try:
            _start_ingestion("daily", limit=None, vision=True)
        except HTTPException:
            log.info("daily sync skipped: a run is already in progress")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    await asyncio.to_thread(warmup)
    scheduler = asyncio.create_task(_daily_sync_loop()) if settings.daily_sync_enabled else None
    yield
    if scheduler:
        scheduler.cancel()


app = FastAPI(
    title="Knowledge Brain API",
    version="1.0.0",
    description="Grounded answers with citations from the Brilliant Directories help center. "
                "Used by the Inbox Agent (Task 2) and Meeting-to-Scope (Task 3).",
    lifespan=lifespan,
)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(ROOT / "kb" / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    with connect() as conn:
        articles = conn.execute("SELECT COUNT(*) AS n FROM articles WHERE status='active'").fetchone()["n"]
        chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE active=1").fetchone()["n"]
    return {"status": "ok" if chunks else "empty", "articles": articles, "chunks": chunks,
            "ingestion_running": bool(_ingestion_task and not _ingestion_task.done()),
            "llm": LLM_PROVIDER if use_llm() else "offline"}


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_key)])
async def query(req: QueryRequest) -> QueryResponse:
    try:
        return await answer_question(req)
    except KnowledgeServiceError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


def _start_ingestion(kind: str, limit: int | None, vision: bool) -> None:
    global _ingestion_task
    if _ingestion_task and not _ingestion_task.done():
        raise HTTPException(status_code=409, detail="an ingestion run is already in progress")
    _ingestion_task = asyncio.create_task(run_ingestion(kind, limit=limit, use_vision=vision))


@app.post("/ingestion/run", status_code=202, dependencies=[Depends(require_key)])
async def ingestion_run(req: IngestionRunRequest) -> dict:
    _start_ingestion("api", req.limit, req.vision)
    return {"started": True}


@app.get("/ingestion/status", dependencies=[Depends(require_key)])
def ingestion_status() -> dict:
    return kb_status()


@app.get("/escalations", response_model=list[Escalation], dependencies=[Depends(require_key)])
def list_escalations(status: str | None = Query(default=None, pattern="^(open|resolved)$")) -> list[dict]:
    return escalations.list_all(status)


@app.post("/escalations", response_model=Escalation, status_code=201, dependencies=[Depends(require_key)])
def create_escalation(req: EscalationCreate) -> dict:
    return escalations.get(escalations.create(req.question, req.reason)) or {}


@app.post("/escalations/{escalation_id}/resolve", response_model=Escalation, dependencies=[Depends(require_key)])
def resolve_escalation(escalation_id: int, req: EscalationResolve) -> dict:
    try:
        return escalations.resolve(escalation_id, req.answer, req.expert, req.add_to_knowledge)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="escalation not found") from e


@app.get("/articles/{article_id}", dependencies=[Depends(require_key)])
def get_article(article_id: int) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT id,url,title,category,folder,lastmod,status,version,body_text FROM articles WHERE id=?",
                           (article_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="article not found")
        images = conn.execute("SELECT url, position, description, legibility FROM images WHERE article_id=? ORDER BY position",
                              (article_id,)).fetchall()
    return dict(row) | {"images": [dict(i) for i in images]}
