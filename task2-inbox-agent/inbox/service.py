"""Inbox workflow: process an email into a draft, record the human's decision, send (simulated) exactly once."""

from __future__ import annotations

import json
import sqlite3
import time

from inbox import agent, autonomy, config, kb_client, learning
from inbox.db import connect, now
from inbox.kb_client import KnowledgeUnavailable
from inbox.llm import ModelError, Usage


class NotFound(Exception):
    pass


def add_email(email_id: str, sender: str, subject: str, body: str, thread_of: str | None = None) -> None:
    with connect() as conn:
        conn.execute("INSERT OR IGNORE INTO emails(id, sender, subject, body, thread_of, received_at) VALUES(?,?,?,?,?,?)",
                     (email_id, sender, subject, body, thread_of, now()))


def load_dataset(split: str | None = None) -> int:
    emails = json.loads((config.ROOT / "data" / "emails.json").read_text(encoding="utf-8"))
    n = 0
    for e in emails:
        if split and e["split"] != split:
            continue
        add_email(e["id"], e["from"], e["subject"], e["body"])
        n += 1
    return n


def _get_email(conn: sqlite3.Connection, email_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM emails WHERE id=?", (email_id,)).fetchone()
    if row is None:
        raise NotFound(email_id)
    return row


async def process_email(email_id: str, *, classify_model: str | None = None, draft_model: str | None = None,
                        prompt_version: str | None = None) -> dict:
    started = time.perf_counter()
    with connect() as conn:
        email = dict(_get_email(conn, email_id))
    version = prompt_version or learning.active_version()
    style_rules = learning.style_rules(version)
    usage = Usage()

    try:
        cls = await agent.classify(email["sender"], email["subject"], email["body"], usage, classify_model)
        kb, kb_error = None, None
        if cls.product_question:
            try:
                kb = await kb_client.ask(cls.product_question, context=email["body"])
            except KnowledgeUnavailable as e:
                kb_error = str(e)
        draft = await agent.write_draft(email["sender"], email["subject"], email["body"], cls, kb, kb_error,
                                        style_rules, usage, draft_model)
    except ModelError as e:
        with connect() as conn:
            conn.execute("UPDATE emails SET status='failed' WHERE id=?", (email_id,))
        raise RuntimeError(f"model unavailable: {e}") from e

    flags, reasons = agent.guard(draft.reply, cls, kb, kb_error, email["subject"], email["body"])
    if draft.needs_human and draft.human_reason:
        reasons.append(draft.human_reason)
    needs_human = bool(draft.needs_human or flags or reasons)
    sources = []
    if kb is not None:
        picked = draft.used_source_numbers or list(range(1, len(kb.sources) + 1))
        sources = [kb.sources[i - 1].model_dump() for i in picked if 1 <= i <= len(kb.sources)]

    latency_ms = int((time.perf_counter() - started) * 1000)
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO drafts(email_id, category, risk, urgency, summary, reply, sources, kb_status, needs_human, "
            "human_reasons, next_action, guard_flags, prompt_version, models, cost_usd, latency_ms, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (email_id, cls.category, cls.risk, cls.urgency, cls.summary, draft.reply, json.dumps(sources),
             kb.status if kb else ("unavailable" if kb_error else "not_needed"), int(needs_human),
             json.dumps(sorted(set(reasons))), draft.next_action, json.dumps(flags), version,
             json.dumps(usage.models or ["offline"]), usage.cost_usd, latency_ms, now()))
        draft_id = int(cur.lastrowid)
        conn.execute("UPDATE emails SET status='drafted' WHERE id=?", (email_id,))

    if autonomy.can_send_alone(cls.category, cls.risk, needs_human, flags):
        _send(email_id, draft_id, email["sender"], draft.reply, mode="autonomous")
        _save_review(draft_id, email_id, cls.category, "auto_sent", draft.reply, True, 0.0, None, "agent", version)
    return get_draft(draft_id)


def get_draft(draft_id: int) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT d.*, e.sender, e.subject, e.body, e.status AS email_status FROM drafts d "
                           "JOIN emails e ON e.id=d.email_id WHERE d.id=?", (draft_id,)).fetchone()
        if row is None:
            raise NotFound(draft_id)
        review = conn.execute("SELECT * FROM reviews WHERE draft_id=? ORDER BY id DESC LIMIT 1", (draft_id,)).fetchone()
    d = dict(row)
    for key in ("sources", "human_reasons", "guard_flags", "models"):
        d[key] = json.loads(d[key])
    d["needs_human"] = bool(d["needs_human"])
    d["review"] = dict(review) if review else None
    return d


def review(draft_id: int, action: str, final_text: str | None, reason: str | None, reviewer: str) -> dict:
    """approve: send draft as is. edit: send the edited text. reject: send a replacement written by the human.
    expert: send nothing, hand to a specialist. Every decision is stored as learning data."""
    d = get_draft(draft_id)
    if d["review"] is not None:
        raise ValueError("this draft was already reviewed")
    if action == "approve":
        final = d["reply"]
    elif action in ("edit", "reject"):
        if not final_text or not final_text.strip():
            raise ValueError(f"{action} needs the text to send")
        final = final_text
    elif action == "expert":
        final = None
    else:
        raise ValueError(f"unknown action {action}")

    unchanged = final is not None and autonomy.normalise(final) == autonomy.normalise(d["reply"]) and not d["guard_flags"]
    ratio = autonomy.edit_ratio(d["reply"], final) if final is not None else 1.0
    _save_review(draft_id, d["email_id"], d["category"], action, final, unchanged, ratio, reason, reviewer,
                 d["prompt_version"])
    if final is not None:
        _send(d["email_id"], draft_id, d["sender"], final, mode="human")
    else:
        with connect() as conn:
            conn.execute("UPDATE emails SET status='escalated' WHERE id=?", (d["email_id"],))
    detail = "sent unchanged" if unchanged else f"{action} (edit ratio {ratio})"
    autonomy.record_outcome(d["category"], unchanged, detail)
    return get_draft(draft_id)


def flag_auto_sent(draft_id: int, reason: str, reviewer: str) -> dict:
    """A human spots a bad autonomous reply: autonomy for that category stops immediately."""
    d = get_draft(draft_id)
    with connect() as conn:
        conn.execute("UPDATE reviews SET unchanged=0, reason=? WHERE draft_id=?", (f"flagged by {reviewer}: {reason}", draft_id))
    return autonomy.record_outcome(d["category"], False, f"auto-sent reply flagged: {reason}")


def _save_review(draft_id, email_id, category, action, final, unchanged, ratio, reason, reviewer, version) -> None:
    with connect() as conn:
        conn.execute("INSERT INTO reviews(draft_id, email_id, category, action, final_text, unchanged, edit_ratio, reason, "
                     "reviewer, prompt_version, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                     (draft_id, email_id, category, action, final, int(unchanged), ratio, reason, reviewer, version, now()))


def _send(email_id: str, draft_id: int, to_addr: str, body: str, mode: str) -> None:
    """Simulated delivery: writes to the outbox table. UNIQUE(email_id) means a retry can never send twice."""
    with connect() as conn:
        conn.execute("INSERT OR IGNORE INTO outbox(email_id, draft_id, to_addr, body, mode, sent_at) VALUES(?,?,?,?,?,?)",
                     (email_id, draft_id, to_addr, body, mode, now()))
        conn.execute("UPDATE emails SET status='sent' WHERE id=?", (email_id,))


def inbox_list() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT e.*, d.id AS draft_id, d.category, d.risk, d.urgency, d.needs_human FROM emails e "
            "LEFT JOIN drafts d ON d.id = (SELECT MAX(id) FROM drafts WHERE email_id = e.id) ORDER BY e.id").fetchall()
    return [dict(r) for r in rows]
