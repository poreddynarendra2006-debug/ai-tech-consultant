"""Ingestion job: sitemap -> plan (new / changed / removed) -> fetch -> parse -> screenshots -> chunks -> vectors.

- Resumable: every article to process sits in `crawl_queue`; if the job stops, the next run continues
  with what is still pending (and retries failures up to the attempt limit).
- Isolated failures: one broken page is recorded and skipped; it never stops the job.
- Incremental: the daily run only touches pages whose sitemap `lastmod` changed, and skips pages whose
  content hash is unchanged. Pages missing from the sitemap are retired so they stop appearing in answers.
"""

from __future__ import annotations

import asyncio
import json
import logging

from kb.config import settings, use_claude
from kb.db import connect, init_db, now
from kb.ingestion.fetcher import PageGone, PoliteFetcher
from kb.ingestion.parser import ParsedArticle, parse_article
from kb.ingestion.sitemap import SitemapEntry, parse_sitemap
from kb.llm import Usage
from kb.multimodal import vision
from kb.retrieval import embedder
from kb.retrieval.chunker import chunk_article
from kb.store import existing_image_descriptions, mark_removed, replace_chunks, replace_images, upsert_article

log = logging.getLogger("kb.ingestion")


def plan(entries: list[SitemapEntry], limit: int | None) -> tuple[list[SitemapEntry], list[int], str]:
    """Decide what to fetch and what to retire. Returns (to_fetch, to_remove, note)."""
    with connect() as conn:
        known = {r["id"]: (r["lastmod"], r["status"]) for r in conn.execute(
            "SELECT id, lastmod, status FROM articles WHERE source='helpcenter'")}
    in_sitemap = {e.article_id for e in entries}
    new = [e for e in entries if e.article_id not in known]
    changed = [e for e in entries if e.article_id in known
               and (known[e.article_id][0] != e.lastmod or known[e.article_id][1] != "active")]
    active = [a for a, (_, status) in known.items() if status == "active"]
    removed = [a for a in active if a not in in_sitemap]

    note = ""
    if limit is not None:
        new = new[: max(0, limit - len(known))]
        note = f"limited to {limit} articles in total"
    # Safety guard: a broken or half-empty sitemap must not wipe the knowledge base.
    if active and len(entries) < 0.5 * len(active):
        removed = []
        note += "; sitemap looked incomplete, removals skipped"
    return new + changed, removed, note.strip("; ")


def enqueue(entries: list[SitemapEntry]) -> None:
    with connect() as conn:
        for e in entries:
            conn.execute(
                "INSERT INTO crawl_queue(url, article_id, lastmod, status, attempts, updated_at) VALUES(?,?,?,'pending',0,?) "
                "ON CONFLICT(url) DO UPDATE SET lastmod=excluded.lastmod, status='pending', attempts=0, error=NULL, "
                "updated_at=excluded.updated_at",
                (e.url, e.article_id, e.lastmod, now()),
            )


def pending_items() -> list[SitemapEntry]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT url, article_id, lastmod FROM crawl_queue WHERE status='pending' OR (status='failed' AND attempts<?)",
            (settings.crawl_max_attempts,),
        ).fetchall()
    return [SitemapEntry(r["url"], r["article_id"], r["lastmod"]) for r in rows]


class Ingestor:
    def __init__(self, fetcher: PoliteFetcher, use_vision: bool) -> None:
        self.fetcher = fetcher
        self.use_vision = use_vision and use_claude()  # no key: skip screenshots, backfill later
        self.vision_sem = asyncio.Semaphore(settings.vision_concurrency)
        self.embed_lock = asyncio.Lock()
        self.vision_usage = Usage(model=settings.vision_model)
        self.images_described = 0
        self.images_failed = 0

    async def process(self, entry: SitemapEntry) -> str:
        html = (await self.fetcher.get(entry.url)).text
        article = parse_article(html, entry.url, entry.article_id)

        with connect() as conn:
            row = conn.execute("SELECT content_hash, status FROM articles WHERE id=?", (entry.article_id,)).fetchone()
            if row and row["content_hash"] == article.content_hash and row["status"] == "active":
                conn.execute("UPDATE articles SET lastmod=?, updated_at=? WHERE id=?", (entry.lastmod, now(), entry.article_id))
                return "unchanged"
            reusable = existing_image_descriptions(conn, entry.article_id)

        images = await self._describe_images(article, reusable)
        descriptions = {img["position"]: img["description"] for img in images if img.get("description")}
        chunks = chunk_article(article, descriptions, settings.chunk_chars)
        async with self.embed_lock:
            vectors = await asyncio.to_thread(embedder.embed_texts, [c.text for c in chunks])

        with connect() as conn:
            outcome = upsert_article(
                conn, article_id=article.article_id, url=article.url, title=article.title, category=article.category,
                folder=article.folder, lastmod=entry.lastmod, content_hash=article.content_hash,
                body_text=article.body_text,
            )
            image_ids = replace_images(conn, article.article_id, images)
            replace_chunks(conn, article.article_id, chunks, vectors, image_ids)
        return outcome

    async def _describe_images(self, article: ParsedArticle, reusable: dict[str, dict]) -> list[dict]:
        async def one(img) -> dict:
            record = {"url": img.url, "position": img.index, "context": img.context}
            old = reusable.get(img.url.split("?")[0])
            if old:
                return record | {k: old[k] for k in ("description", "legibility", "model")}
            if not self.use_vision:
                return record
            async with self.vision_sem:
                try:
                    reading = await vision.describe_image(self.fetcher, img.url, article.title, img.context, self.vision_usage)
                except Exception as e:  # one bad image must not fail the article
                    log.warning("vision failed for %s: %s", img.url, e)
                    self.images_failed += 1
                    return record
            if reading is None:
                return record
            self.images_described += 1
            return record | {"description": vision.as_text(reading), "legibility": reading.legibility,
                             "model": f"{settings.vision_model}/{vision.PROMPT_VERSION}"}

        return list(await asyncio.gather(*(one(img) for img in article.images)))


async def run_ingestion(kind: str = "daily", limit: int | None = None, use_vision: bool = True) -> dict:
    init_db()
    with connect() as conn:
        conn.execute("UPDATE runs SET status='interrupted' WHERE status='running'")
        run_id = conn.execute("INSERT INTO runs(kind, status, started_at) VALUES(?, 'running', ?)", (kind, now())).lastrowid

    counts = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "failed": 0}
    note = ""
    async with PoliteFetcher() as fetcher:
        try:
            sitemap = await fetcher.get(settings.sitemap_url)
            entries = parse_sitemap(sitemap.content, settings.article_url_marker)
        except Exception as e:
            _finish(run_id, "failed", counts, f"sitemap: {e}")
            raise

        to_fetch, to_remove, note = plan(entries, limit)
        enqueue(to_fetch)
        with connect() as conn:
            for article_id in to_remove:
                mark_removed(conn, article_id)
        counts["removed"] = len(to_remove)

        ingestor = Ingestor(fetcher, use_vision)
        items = pending_items()
        log.info("run %s: %d to process, %d removed (%s)", run_id, len(items), len(to_remove), note)

        async def handle(entry: SitemapEntry) -> None:
            try:
                outcome = await ingestor.process(entry)
                counts[outcome] += 1
                status, error = "done", None
            except PageGone as e:
                # Listed in the sitemap but deleted: make sure it can't be cited, and don't retry.
                with connect() as conn:
                    if conn.execute("SELECT 1 FROM articles WHERE id=?", (entry.article_id,)).fetchone():
                        mark_removed(conn, entry.article_id)
                counts["failed"] += 1
                status, error = "gone", str(e)[:500]
            except Exception as e:
                counts["failed"] += 1
                status, error = "failed", f"{type(e).__name__}: {e}"[:500]
                log.warning("failed %s: %s", entry.url, error)
            with connect() as conn:
                conn.execute(
                    "UPDATE crawl_queue SET status=?, error=?, attempts=attempts+1, updated_at=? WHERE url=?",
                    (status, error, now(), entry.url),
                )
            done = sum(counts.values()) - counts["removed"]
            if done % 10 == 0:
                log.info("progress %d/%d %s", done, len(items), counts)
                _progress(run_id, counts)

        await asyncio.gather(*(handle(e) for e in items))

    vision_note = {
        "images_described": ingestor.images_described,
        "images_failed": ingestor.images_failed,
        "vision_cost_usd": ingestor.vision_usage.cost_usd,
    }
    _finish(run_id, "finished", counts, json.dumps({"note": note, **vision_note}))
    return {"run_id": run_id, **counts, "note": note, **vision_note}


def _progress(run_id: int, counts: dict) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE runs SET added=?, updated=?, unchanged=?, removed=?, failed=? WHERE id=?",
            (counts["added"], counts["updated"], counts["unchanged"], counts["removed"], counts["failed"], run_id),
        )


def _finish(run_id: int, status: str, counts: dict, notes: str) -> None:
    _progress(run_id, counts)
    with connect() as conn:
        conn.execute("UPDATE runs SET status=?, finished_at=?, notes=? WHERE id=?", (status, now(), notes, run_id))
