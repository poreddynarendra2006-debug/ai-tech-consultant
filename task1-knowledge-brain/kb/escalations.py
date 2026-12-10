"""Human-expert loop: unanswered questions become tasks; an expert's answer becomes searchable knowledge."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from kb.config import ROOT
from kb.db import connect, now
from kb.retrieval import embedder
from kb.retrieval.chunker import Chunk
from kb.store import replace_chunks, upsert_article

EXPERT_ID_OFFSET = 9_000_000_000  # expert answers get ids far away from help-center article ids
EVAL_FILE = ROOT / "evaluation" / "escalated_questions.jsonl"


def create(question: str, reason: str, evidence: list[dict] | None = None) -> int:
    """Create a task, or return the open task for the same question (no duplicate tickets)."""
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM escalations WHERE status='open' AND lower(trim(question))=lower(trim(?))", (question,)
        ).fetchone()
        if row:
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO escalations(question, reason, evidence, status, created_at) VALUES(?,?,?,'open',?)",
            (question, reason, json.dumps(evidence or []), now()),
        )
        return int(cur.lastrowid)


def list_all(status: str | None = None) -> list[dict]:
    with connect() as conn:
        if status:
            rows = conn.execute("SELECT * FROM escalations WHERE status=? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM escalations ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def get(escalation_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM escalations WHERE id=?", (escalation_id,)).fetchone()
    return dict(row) if row else None


def resolve(escalation_id: int, answer: str, expert: str, add_to_knowledge: bool = True) -> dict:
    task = get(escalation_id)
    if task is None:
        raise KeyError(escalation_id)

    article_id = None
    if add_to_knowledge:
        article_id = EXPERT_ID_OFFSET + escalation_id
        title = f"Expert answer: {task['question']}"
        body = f"Question: {task['question']}\nAnswer (from {expert}, support expert): {answer}"
        chunk = Chunk(idx=0, heading=None, text=f"{title}\n{body}")
        vectors = embedder.embed_texts([chunk.text])
        with connect() as conn:
            _save_expert_article(conn, article_id, escalation_id, title, body)
            replace_chunks(conn, article_id, [chunk], vectors, {})

    with connect() as conn:
        conn.execute(
            "UPDATE escalations SET status='resolved', answer=?, expert=?, article_id=?, resolved_at=? WHERE id=?",
            (answer, expert, article_id, now(), escalation_id),
        )
    _append_to_eval_set(task["question"], answer)
    return get(escalation_id) or {}


def _save_expert_article(conn: sqlite3.Connection, article_id: int, escalation_id: int, title: str, body: str) -> None:
    upsert_article(
        conn, article_id=article_id, url=f"expert://escalations/{escalation_id}", title=title, category="Expert answers",
        folder=None, lastmod=now(), content_hash=hashlib.sha256(body.encode()).hexdigest(), body_text=body,
        source="expert",
    )


def _append_to_eval_set(question: str, answer: str, path: Path | None = None) -> None:
    """Every question we failed on becomes a future test case."""
    path = path or EVAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"question": question, "expert_answer": answer, "added_at": now()}) + "\n")
