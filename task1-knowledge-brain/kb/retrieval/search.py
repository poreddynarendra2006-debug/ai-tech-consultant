"""Hybrid search: vector similarity (meaning) + SQLite FTS5 BM25 (exact words), merged with
reciprocal rank fusion. Modes 'vector' and 'keyword' exist so evals can compare the three.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from typing import Literal

import numpy as np

from kb.db import connect, index_version
from kb.retrieval import embedder

Mode = Literal["hybrid", "vector", "keyword"]
RRF_K = 60
MAX_CHUNKS_PER_ARTICLE = 2


@dataclass
class Hit:
    chunk_id: int
    article_id: int
    title: str
    url: str
    heading: str | None
    text: str
    image_ids: list[int]
    similarity: float  # cosine similarity of the query and chunk vectors (0..1); used for the "do we know?" gate
    score: float  # fused rank score; used only for ordering


class _VectorIndex:
    """Vectors of active chunks held in memory; reloaded when the store's index_version changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version = -1
        self._ids = np.zeros(0, dtype=np.int64)
        self._matrix = np.zeros((0, 384), dtype=np.float32)

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        with connect() as conn:
            version = index_version(conn)
            with self._lock:
                if version != self._version:
                    rows = conn.execute("SELECT id, embedding FROM chunks WHERE active=1 AND embedding IS NOT NULL").fetchall()
                    self._ids = np.array([r["id"] for r in rows], dtype=np.int64)
                    self._matrix = (
                        np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                        if rows else np.zeros((0, 384), dtype=np.float32)
                    )
                    self._version = version
                return self._ids, self._matrix


_index = _VectorIndex()


def _fts_query(question: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", question.lower()) if len(w) > 2]
    return " OR ".join(f'"{w}"' for w in words[:20])


def vector_ranking(question: str, limit: int = 30) -> list[tuple[int, float]]:
    ids, matrix = _index.get()
    if len(ids) == 0:
        return []
    sims = matrix @ embedder.embed_query(question)
    top = np.argsort(-sims)[:limit]
    return [(int(ids[i]), float(sims[i])) for i in top]


def keyword_ranking(question: str, limit: int = 30) -> list[int]:
    q = _fts_query(question)
    if not q:
        return []
    with connect() as conn:
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (q, limit)
        ).fetchall()
    return [int(r["rowid"]) for r in rows]


def rrf(rankings: list[list[int]]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    return scores


def search(question: str, top_k: int = 6, mode: Mode = "hybrid") -> list[Hit]:
    vec = vector_ranking(question) if mode in ("hybrid", "vector") else []
    kw = keyword_ranking(question) if mode in ("hybrid", "keyword") else []
    sims = dict(vec)
    fused = rrf([[c for c, _ in vec], kw])
    ordered = sorted(fused, key=lambda c: -fused[c])
    if not ordered:
        return []

    with connect() as conn:
        placeholders = ",".join("?" * len(ordered))
        rows = conn.execute(
            f"SELECT c.id, c.article_id, c.heading, c.text, c.image_ids, c.embedding, a.title, a.url "
            f"FROM chunks c JOIN articles a ON a.id = c.article_id "
            f"WHERE c.id IN ({placeholders}) AND c.active=1 AND a.status='active'",
            ordered,
        ).fetchall()
    by_id = {r["id"]: r for r in rows}

    q_vec = None
    hits: list[Hit] = []
    per_article: dict[int, int] = {}
    for chunk_id in ordered:
        row = by_id.get(chunk_id)
        if row is None:
            continue
        if per_article.get(row["article_id"], 0) >= MAX_CHUNKS_PER_ARTICLE:
            continue
        sim = sims.get(chunk_id)
        if sim is None:  # keyword-only hit: compute its similarity so the relevance gate still works
            if q_vec is None:
                q_vec = embedder.embed_query(question)
            sim = float(np.frombuffer(row["embedding"], dtype=np.float32) @ q_vec)
        per_article[row["article_id"]] = per_article.get(row["article_id"], 0) + 1
        hits.append(Hit(chunk_id, row["article_id"], row["title"], row["url"], row["heading"], row["text"],
                        json.loads(row["image_ids"]), round(sim, 4), round(fused[chunk_id], 5)))
        if len(hits) >= top_k:
            break
    return hits


def warmup() -> None:
    """Load the embedding model and vectors at startup so the first user doesn't wait ~40 s."""
    _index.get()
    embedder.embed_query("warmup")
