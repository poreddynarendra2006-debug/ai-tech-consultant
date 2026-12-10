"""Write and retire knowledge: one place that keeps articles, images, chunks and the text index in sync."""

from __future__ import annotations

import json
import sqlite3

import numpy as np

from kb.db import bump_index_version, now
from kb.retrieval.chunker import Chunk


def upsert_article(
    conn: sqlite3.Connection,
    *,
    article_id: int,
    url: str,
    title: str,
    category: str | None,
    folder: str | None,
    lastmod: str | None,
    content_hash: str,
    body_text: str,
    source: str = "helpcenter",
) -> str:
    """Insert or update the article row. Returns 'added' or 'updated'."""
    existing = conn.execute("SELECT version FROM articles WHERE id=?", (article_id,)).fetchone()
    ts = now()
    if existing is None:
        conn.execute(
            "INSERT INTO articles(id,url,title,category,folder,lastmod,content_hash,body_text,source,status,version,first_seen,updated_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,'active',1,?,?)",
            (article_id, url, title, category, folder, lastmod, content_hash, body_text, source, ts, ts),
        )
        return "added"
    conn.execute(
        "UPDATE articles SET url=?,title=?,category=?,folder=?,lastmod=?,content_hash=?,body_text=?,source=?,"
        "status='active',version=version+1,updated_at=? WHERE id=?",
        (url, title, category, folder, lastmod, content_hash, body_text, source, ts, article_id),
    )
    return "updated"


def replace_images(conn: sqlite3.Connection, article_id: int, images: list[dict]) -> dict[int, int]:
    """Replace the article's images. Returns {position -> image row id}."""
    conn.execute("DELETE FROM images WHERE article_id=?", (article_id,))
    ids: dict[int, int] = {}
    by_url: dict[str, int] = {}
    for img in images:
        if img["url"] in by_url:  # the same screenshot used twice in one article: store it once
            ids[img["position"]] = by_url[img["url"]]
            continue
        cur = conn.execute(
            "INSERT INTO images(article_id,url,position,context,description,legibility,model) VALUES(?,?,?,?,?,?,?)",
            (article_id, img["url"], img["position"], img.get("context"), img.get("description"),
             img.get("legibility"), img.get("model")),
        )
        ids[img["position"]] = by_url[img["url"]] = int(cur.lastrowid)
    return ids


def replace_chunks(
    conn: sqlite3.Connection, article_id: int, chunks: list[Chunk], vectors: np.ndarray, image_row_ids: dict[int, int]
) -> None:
    _delete_chunks(conn, article_id)
    for chunk, vec in zip(chunks, vectors, strict=True):
        image_ids = [image_row_ids[i] for i in chunk.image_indexes if i in image_row_ids]
        cur = conn.execute(
            "INSERT INTO chunks(article_id,idx,heading,text,image_ids,embedding,active) VALUES(?,?,?,?,?,?,1)",
            (article_id, chunk.idx, chunk.heading, chunk.text, json.dumps(image_ids), vec.astype(np.float32).tobytes()),
        )
        conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES(?,?)", (cur.lastrowid, chunk.text))
    bump_index_version(conn)


def mark_removed(conn: sqlite3.Connection, article_id: int) -> None:
    """A removed article must never be cited again: deactivate it and drop its chunks from both indexes."""
    conn.execute("UPDATE articles SET status='removed', updated_at=? WHERE id=?", (now(), article_id))
    _delete_chunks(conn, article_id)
    bump_index_version(conn)


def _delete_chunks(conn: sqlite3.Connection, article_id: int) -> None:
    old = [r["id"] for r in conn.execute("SELECT id FROM chunks WHERE article_id=?", (article_id,))]
    for chunk_id in old:
        conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (chunk_id,))
    conn.execute("DELETE FROM chunks WHERE article_id=?", (article_id,))


def existing_image_descriptions(conn: sqlite3.Connection, article_id: int) -> dict[str, dict]:
    """Reuse descriptions of unchanged screenshots so we don't pay the vision model twice."""
    rows = conn.execute(
        "SELECT url, description, legibility, model FROM images WHERE article_id=? AND description IS NOT NULL",
        (article_id,),
    )
    return {r["url"].split("?")[0]: dict(r) for r in rows}
