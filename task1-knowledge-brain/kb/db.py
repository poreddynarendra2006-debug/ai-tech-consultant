"""SQLite storage: articles, images, chunks (+ full-text index), crawl queue, runs, escalations, query log.

One file database keeps the project runnable with one command. Vectors are stored as float32 blobs
next to the chunk text; search loads them into a NumPy matrix (fine for a few thousand chunks).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from kb.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id            INTEGER PRIMARY KEY,
    url           TEXT UNIQUE NOT NULL,
    title         TEXT NOT NULL,
    category      TEXT,
    folder        TEXT,
    lastmod       TEXT,
    content_hash  TEXT,
    body_text     TEXT,
    source        TEXT NOT NULL DEFAULT 'helpcenter',   -- helpcenter | expert
    status        TEXT NOT NULL DEFAULT 'active',       -- active | removed
    version       INTEGER NOT NULL DEFAULT 1,
    first_seen    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id  INTEGER NOT NULL,
    url         TEXT NOT NULL,
    position    INTEGER NOT NULL,
    context     TEXT,
    description TEXT,
    legibility  TEXT,
    model       TEXT,
    UNIQUE(article_id, url)
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id  INTEGER NOT NULL,
    idx         INTEGER NOT NULL,
    heading     TEXT,
    text        TEXT NOT NULL,
    image_ids   TEXT NOT NULL DEFAULT '[]',
    embedding   BLOB,
    active      INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS chunks_article ON chunks(article_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='porter');
CREATE TABLE IF NOT EXISTS crawl_queue (
    url         TEXT PRIMARY KEY,
    article_id  INTEGER NOT NULL,
    lastmod     TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',   -- pending | done | failed
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,                     -- running | finished | failed
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    added       INTEGER DEFAULT 0,
    updated     INTEGER DEFAULT 0,
    unchanged   INTEGER DEFAULT 0,
    removed     INTEGER DEFAULT 0,
    failed      INTEGER DEFAULT 0,
    notes       TEXT
);
CREATE TABLE IF NOT EXISTS escalations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    question    TEXT NOT NULL,
    reason      TEXT NOT NULL,
    evidence    TEXT NOT NULL DEFAULT '[]',
    status      TEXT NOT NULL DEFAULT 'open',      -- open | resolved
    answer      TEXT,
    expert      TEXT,
    article_id  INTEGER,
    created_at  TEXT NOT NULL,
    resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS query_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id    TEXT,
    question      TEXT NOT NULL,
    status        TEXT NOT NULL,
    model         TEXT,
    latency_ms    INTEGER,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def init_db(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    db_path = path or settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def bump_index_version(conn: sqlite3.Connection) -> None:
    """Tell the search cache that chunks changed, so it reloads vectors on the next query."""
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('index_version', '1') "
        "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"
    )


def index_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key='index_version'").fetchone()
    return int(row["value"]) if row else 0
