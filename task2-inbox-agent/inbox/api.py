"""Inbox Agent API + review screen. Run: uvicorn inbox.api:app --port 8002"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from inbox import autonomy, config, learning, service
from inbox.db import connect, init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Inbox Agent API", version="1.0.0", lifespan=lifespan,
              description="Drafts customer email replies using the Knowledge Brain API; a human approves, edits or rejects.")


class NewEmail(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    sender: str = Field(min_length=3, max_length=200)
    subject: str = Field(max_length=300)
    body: str = Field(min_length=1, max_length=20000)
    thread_of: str | None = None


class Review(BaseModel):
    action: Literal["approve", "edit", "reject", "expert"]
    final_text: str | None = Field(default=None, max_length=10000)
    reason: str | None = Field(default=None, max_length=500)
    reviewer: str = Field(default="reviewer", max_length=100)


class Flag(BaseModel):
    reason: str = Field(min_length=3, max_length=500)
    reviewer: str = "reviewer"


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(config.ROOT / "inbox" / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": config.LLM_PROVIDER if config.use_llm() else "offline", "kb_url": config.KB_URL}


@app.get("/emails")
def list_emails() -> list[dict]:
    return service.inbox_list()


@app.post("/emails", status_code=201)
def add_email(e: NewEmail) -> dict:
    service.add_email(e.id, e.sender, e.subject, e.body, e.thread_of)
    return {"id": e.id}


@app.post("/emails/load-dataset")
def load_dataset(split: Literal["dev", "test"] | None = None) -> dict:
    return {"loaded": service.load_dataset(split)}


@app.post("/emails/{email_id}/process")
async def process(email_id: str) -> dict:
    try:
        return await service.process_email(email_id)
    except service.NotFound as e:
        raise HTTPException(404, "email not found") from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/emails/{email_id}/draft")
def latest_draft(email_id: str) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT MAX(id) AS id FROM drafts WHERE email_id=?", (email_id,)).fetchone()
    if not row or row["id"] is None:
        raise HTTPException(404, "no draft yet")
    return service.get_draft(row["id"])


@app.post("/drafts/{draft_id}/review")
def review(draft_id: int, r: Review) -> dict:
    try:
        return service.review(draft_id, r.action, r.final_text, r.reason, r.reviewer)
    except service.NotFound as e:
        raise HTTPException(404, "draft not found") from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.post("/drafts/{draft_id}/flag")
def flag(draft_id: int, f: Flag) -> dict:
    try:
        return service.flag_auto_sent(draft_id, f.reason, f.reviewer)
    except service.NotFound as e:
        raise HTTPException(404, "draft not found") from e


@app.get("/autonomy")
def autonomy_state() -> dict:
    return autonomy.state()


@app.post("/autonomy/{category}/{switch}")
def autonomy_switch(category: str, switch: Literal["enable", "disable"], who: str = "reviewer") -> dict:
    try:
        return autonomy.set_enabled(category, switch == "enable", who)
    except PermissionError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/prompts")
def prompts() -> list[dict]:
    return learning.versions()


@app.post("/prompts/learn")
async def learn() -> dict:
    try:
        return await learning.propose_version()
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.post("/prompts/{version}/activate")
def activate(version: str, eval_score: float | None = None) -> dict:
    try:
        learning.activate(version, eval_score)
    except KeyError as e:
        raise HTTPException(404, "unknown prompt version") from e
    return {"active": version}
