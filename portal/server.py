"""Consultant Console: one front end for all three services.

It serves a single web app and forwards /api/kb/*, /api/inbox/* and /api/scope/* to the three services unchanged,
so each task stays its own service with its own API (the portal holds no logic and no data).
Run: uvicorn portal.server:app --port 8000   (or simply: python run.py)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
SERVICES = {
    "kb": os.environ.get("KB_URL", "http://localhost:8001"),
    "inbox": os.environ.get("INBOX_URL", "http://localhost:8002"),
    "scope": os.environ.get("SCOPE_URL", "http://localhost:8003"),
}
PASS_HEADERS = {"content-type", "x-api-key", "accept"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Agent runs with Claude can take minutes (a whole meeting through five agents), so the timeout is generous.
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0))
    yield
    await app.state.http.aclose()


app = FastAPI(title="Consultant Console", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health", include_in_schema=False)
def health() -> dict:
    return {"status": "ok", "services": SERVICES}


@app.get("/api/status")
async def status(request: Request) -> dict:
    """Health of every service in one call (used by the sidebar dots and the home page)."""
    out = {}
    for name, base in SERVICES.items():
        try:
            r = await request.app.state.http.get(f"{base}/health", timeout=3.0)
            out[name] = {"up": r.status_code == 200, **(r.json() if r.status_code == 200 else {})}
        except httpx.HTTPError:
            out[name] = {"up": False}
    return out


@app.api_route("/api/{service}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def forward(service: str, path: str, request: Request) -> Response:
    base = SERVICES.get(service)
    if base is None:
        return JSONResponse({"detail": f"unknown service '{service}'"}, status_code=404)
    headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
    try:
        r = await request.app.state.http.request(request.method, f"{base}/{path}", params=request.query_params,
                                                 content=await request.body(), headers=headers)
    except httpx.TimeoutException:
        return JSONResponse({"detail": f"{service} service took too long to answer"}, status_code=504)
    except httpx.HTTPError:
        return JSONResponse({"detail": f"{service} service is not running (start it with: python run.py)"}, status_code=502)
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
