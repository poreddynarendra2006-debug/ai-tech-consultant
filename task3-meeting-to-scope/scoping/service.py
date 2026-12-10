"""Projects, meetings and runs. A run = one pass of the agent team over a meeting. Nothing leaves without approval."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from scoping import agents, changes, config, transcript
from scoping.clients import ModelError, Usage
from scoping.models import MergedRequirements

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (id INTEGER PRIMARY KEY AUTOINCREMENT, client TEXT NOT NULL, name TEXT NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meetings (id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL, title TEXT NOT NULL,
    meeting_date TEXT, transcript TEXT NOT NULL, is_follow_up INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL, meeting_id INTEGER NOT NULL,
    baseline_run_id INTEGER, status TEXT NOT NULL,           -- draft | approved | superseded | failed
    artifacts TEXT NOT NULL, prompt_version TEXT NOT NULL, models TEXT NOT NULL, cost_usd REAL NOT NULL,
    latency_ms INTEGER NOT NULL, created_at TEXT NOT NULL, approved_by TEXT, approved_at TEXT, approval_note TEXT);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


class NotFound(Exception):
    pass


class NotApproved(Exception):
    pass


def create_project(client: str, name: str) -> int:
    with connect() as conn:
        return int(conn.execute("INSERT INTO projects(client, name, created_at) VALUES(?,?,?)",
                                (client, name, now())).lastrowid)


def add_meeting(project_id: int, title: str, raw: str, meeting_date: str | None = None) -> int:
    """The first meeting of a project is the original; later meetings are follow-ups linked to the same project."""
    with connect() as conn:
        if not conn.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
            raise NotFound("project")
        follow = conn.execute("SELECT COUNT(*) FROM meetings WHERE project_id=?", (project_id,)).fetchone()[0] > 0
        return int(conn.execute("INSERT INTO meetings(project_id, title, meeting_date, transcript, is_follow_up, created_at) "
                                "VALUES(?,?,?,?,?,?)", (project_id, title, meeting_date, raw, int(follow), now())).lastrowid)


def approved_baseline(project_id: int) -> sqlite3.Row | None:
    with connect() as conn:
        return conn.execute("SELECT * FROM runs WHERE project_id=? AND status='approved' ORDER BY id DESC LIMIT 1",
                            (project_id,)).fetchone()


def _hours_by_requirement(artifacts: dict) -> dict[str, float]:
    per_deliverable: dict[str, float] = {}
    for t in artifacts["estimate"]["tasks"]:
        per_deliverable[t["deliverable_id"]] = per_deliverable.get(t["deliverable_id"], 0) + t["hours_likely"]
    out: dict[str, float] = {}
    for d in artifacts["scope"]["deliverables"]:
        ids = d["requirement_ids"] or [d["id"]]
        for rid in ids:
            out[rid] = out.get(rid, 0) + per_deliverable.get(d["id"], 0) / len(ids)
    return out


async def run_meeting(meeting_id: int) -> dict:
    started = time.perf_counter()
    with connect() as conn:
        meeting = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        if meeting is None:
            raise NotFound("meeting")
        project = conn.execute("SELECT * FROM projects WHERE id=?", (meeting["project_id"],)).fetchone()
    lines, _ = transcript.parse(meeting["transcript"])
    baseline_row = approved_baseline(project["id"]) if meeting["is_follow_up"] else None
    if meeting["is_follow_up"] and baseline_row is None:
        raise NotApproved("approve the scope of the first meeting before processing a follow-up")
    baseline_art = json.loads(baseline_row["artifacts"]) if baseline_row else None
    baseline_reqs = baseline_art["requirements"]["requirements"] if baseline_art else None

    usage = Usage()
    try:
        merged: MergedRequirements = await agents.analyse(lines, baseline_reqs, usage)
        carried: list[str] = []
        if baseline_reqs:
            merged, carried = changes.carry_over(merged, baseline_reqs)
        feas = await agents.check_feasibility(merged.requirements, usage)
        scope = await agents.write_scope(merged, feas, usage)
        est = await agents.estimate(scope, feas, usage)
        totals = {
            "hours_low": round(sum(t.hours_low for t in est.tasks), 1),
            "hours_likely": round(sum(t.hours_likely for t in est.tasks), 1),
            "hours_high": round(sum(t.hours_high for t in est.tasks), 1),
            "rate": config.HOURLY_RATE, "currency": config.CURRENCY,
        }
        totals["price_likely"] = round(totals["hours_likely"] * config.HOURLY_RATE)
        totals["price_range"] = [round(totals["hours_low"] * config.HOURLY_RATE), round(totals["hours_high"] * config.HOURLY_RATE)]
        proposal = await agents.write_proposal(project["client"], merged, scope, est, totals, usage)
    except ModelError as e:
        raise RuntimeError(f"model unavailable: {e}") from e

    artifacts = {
        "meeting": {"id": meeting_id, "title": meeting["title"], "is_follow_up": bool(meeting["is_follow_up"]),
                    "lines": len(lines), "sections": len(transcript.sections(lines, config.SECTION_CHARS))},
        "requirements": merged.model_dump(), "carried_over": carried,
        "feasibility": [f.model_dump() for f in feas], "scope": scope.model_dump(), "estimate": est.model_dump(),
        "totals": totals, "proposal": proposal, "review_issues": agents.review(merged, scope, est),
        "cost_by_agent": usage.by_agent(),
    }
    if baseline_art:
        artifacts["change_report"] = changes.change_report(
            baseline_reqs, merged, _hours_by_requirement(baseline_art), _hours_by_requirement(artifacts),
            baseline_art["requirements"]["deadline"])
    latency_ms = int((time.perf_counter() - started) * 1000)
    with connect() as conn:
        run_id = conn.execute(
            "INSERT INTO runs(project_id, meeting_id, baseline_run_id, status, artifacts, prompt_version, models, cost_usd, "
            "latency_ms, created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (project["id"], meeting_id, baseline_row["id"] if baseline_row else None, "draft", json.dumps(artifacts),
             agents.PROMPT_VERSION, json.dumps(sorted({c["model"] for c in usage.calls}) or ["offline"]),
             usage.cost_usd, latency_ms, now())).lastrowid
    return get_run(int(run_id))


def get_run(run_id: int) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise NotFound("run")
    d = dict(row)
    d["artifacts"] = json.loads(d["artifacts"])
    d["models"] = json.loads(d["models"])
    return d


def approve(run_id: int, reviewer: str, note: str | None) -> dict:
    run = get_run(run_id)
    if run["status"] != "draft":
        raise ValueError(f"run is {run['status']}, only drafts can be approved")
    if run["artifacts"]["review_issues"] and not note:
        raise ValueError("this draft has review issues: add a note explaining why it is OK to approve")
    with connect() as conn:
        conn.execute("UPDATE runs SET status='superseded' WHERE project_id=? AND status='approved'", (run["project_id"],))
        conn.execute("UPDATE runs SET status='approved', approved_by=?, approved_at=?, approval_note=? WHERE id=?",
                     (reviewer, now(), note, run_id))
    return get_run(run_id)


def export_proposal(run_id: int) -> str:
    """The only way a proposal leaves the system. Unapproved drafts are refused."""
    run = get_run(run_id)
    if run["status"] not in ("approved", "superseded"):
        raise NotApproved("a human must approve this scope before it can be sent to the client")
    return run["artifacts"]["proposal"]


def projects() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
        out = []
        for p in rows:
            meetings = [dict(m) | {"transcript": None} for m in conn.execute(
                "SELECT id, title, meeting_date, is_follow_up FROM meetings WHERE project_id=? ORDER BY id", (p["id"],))]
            runs = [dict(r) for r in conn.execute(
                "SELECT id, meeting_id, status, cost_usd, latency_ms, created_at, approved_by FROM runs WHERE project_id=? "
                "ORDER BY id", (p["id"],))]
            out.append(dict(p) | {"meetings": meetings, "runs": runs})
    return out


def load_samples() -> list[int]:
    """Creates the two sample projects from transcripts/ (A + follow-up C, and B)."""
    folder = config.ROOT / "transcripts"
    a = create_project("Green Thumb Garden Directory", "Search, filters and mobile")
    add_meeting(a, "Meeting A - Website improvements", (folder / "meeting_a_website.txt").read_text(encoding="utf-8"), "2026-12-01")
    add_meeting(a, "Meeting C - Follow-up", (folder / "meeting_c_followup.txt").read_text(encoding="utf-8"), "2026-12-08")
    b = create_project("CraftBazaar Artisans Network", "Paid memberships")
    add_meeting(b, "Meeting B - E-commerce workflow", (folder / "meeting_b_ecommerce.txt").read_text(encoding="utf-8"), "2026-12-03")
    return [a, b]
