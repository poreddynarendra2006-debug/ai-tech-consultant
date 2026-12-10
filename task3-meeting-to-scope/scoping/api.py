"""Meeting-to-Scope API + Scope Builder screen. Run: uvicorn scoping.api:app --port 8003"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from scoping import config, service


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.init_db()
    yield


app = FastAPI(title="Meeting-to-Scope API", version="1.0.0", lifespan=lifespan,
              description="Turns client meeting transcripts into requirements, scope, estimate and proposal. "
                          "Checks product capabilities through the Knowledge Brain API. Human approval required.")


class NewProject(BaseModel):
    client: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)


class NewMeeting(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    transcript: str = Field(min_length=20, max_length=400_000)
    meeting_date: str | None = None


class Approval(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    note: str | None = Field(default=None, max_length=1000)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(config.ROOT / "scoping" / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": config.LLM_PROVIDER if config.use_llm() else "offline", "kb_url": config.KB_URL}


@app.get("/projects")
def projects() -> list[dict]:
    return service.projects()


@app.post("/projects", status_code=201)
def create_project(p: NewProject) -> dict:
    return {"id": service.create_project(p.client, p.name)}


@app.post("/projects/load-samples")
def load_samples() -> dict:
    return {"projects": service.load_samples()}


@app.post("/projects/{project_id}/meetings", status_code=201)
def add_meeting(project_id: int, m: NewMeeting) -> dict:
    try:
        return {"id": service.add_meeting(project_id, m.title, m.transcript, m.meeting_date)}
    except service.NotFound as e:
        raise HTTPException(404, "project not found") from e


@app.post("/meetings/{meeting_id}/run")
async def run(meeting_id: int) -> dict:
    try:
        return await service.run_meeting(meeting_id)
    except service.NotFound as e:
        raise HTTPException(404, str(e)) from e
    except service.NotApproved as e:
        raise HTTPException(409, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/runs/{run_id}")
def get_run(run_id: int) -> dict:
    try:
        return service.get_run(run_id)
    except service.NotFound as e:
        raise HTTPException(404, "run not found") from e


@app.post("/runs/{run_id}/approve")
def approve(run_id: int, a: Approval) -> dict:
    try:
        return service.approve(run_id, a.reviewer, a.note)
    except service.NotFound as e:
        raise HTTPException(404, "run not found") from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/runs/{run_id}/proposal.md", response_class=PlainTextResponse)
def proposal(run_id: int) -> str:
    try:
        return service.export_proposal(run_id)
    except service.NotFound as e:
        raise HTTPException(404, "run not found") from e
    except service.NotApproved as e:
        raise HTTPException(409, str(e)) from e
