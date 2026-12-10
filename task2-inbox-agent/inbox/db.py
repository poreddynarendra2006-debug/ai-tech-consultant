"""Inbox storage: emails, drafts, human reviews (the learning data), autonomy state, prompt versions, outbox."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from inbox import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS emails (
    id          TEXT PRIMARY KEY,
    sender      TEXT NOT NULL,
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    thread_of   TEXT,
    received_at TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'new'      -- new | drafted | sent | rejected | escalated | failed
);
CREATE TABLE IF NOT EXISTS drafts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id        TEXT NOT NULL,
    category        TEXT NOT NULL,
    risk            TEXT NOT NULL,
    urgency         TEXT NOT NULL,
    summary         TEXT NOT NULL,
    reply           TEXT NOT NULL,
    sources         TEXT NOT NULL DEFAULT '[]',
    kb_status       TEXT,
    needs_human     INTEGER NOT NULL,
    human_reasons   TEXT NOT NULL DEFAULT '[]',
    next_action     TEXT,
    guard_flags     TEXT NOT NULL DEFAULT '[]',
    prompt_version  TEXT NOT NULL,
    models          TEXT NOT NULL,
    cost_usd        REAL NOT NULL DEFAULT 0,
    latency_ms      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id      INTEGER NOT NULL,
    email_id      TEXT NOT NULL,
    category      TEXT NOT NULL,
    action        TEXT NOT NULL,           -- approve | edit | reject | expert | auto_sent
    final_text    TEXT,
    unchanged     INTEGER NOT NULL,        -- 1 when the sent text equals the draft (normalised)
    edit_ratio    REAL NOT NULL DEFAULT 0, -- 0 = identical, 1 = completely rewritten
    reason        TEXT,
    reviewer      TEXT,
    prompt_version TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS autonomy (
    category     TEXT PRIMARY KEY,
    streak       INTEGER NOT NULL DEFAULT 0,
    eligible     INTEGER NOT NULL DEFAULT 0,
    enabled      INTEGER NOT NULL DEFAULT 0,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS autonomy_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    category   TEXT NOT NULL,
    event      TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    version     TEXT PRIMARY KEY,
    parent      TEXT,
    style_rules TEXT NOT NULL DEFAULT '',
    reason      TEXT,
    eval_score  REAL,
    active      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id    TEXT NOT NULL UNIQUE,      -- UNIQUE: a retry can never send twice
    draft_id    INTEGER NOT NULL,
    to_addr     TEXT NOT NULL,
    body        TEXT NOT NULL,
    mode        TEXT NOT NULL,             -- human | autonomous
    sent_at     TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    db_path = path or config.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        if not conn.execute("SELECT 1 FROM prompt_versions").fetchone():
            conn.execute("INSERT INTO prompt_versions(version, parent, style_rules, reason, active, created_at) "
                         "VALUES('draft_v1', NULL, '', 'initial prompt', 1, ?)", (now(),))
