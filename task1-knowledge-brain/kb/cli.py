"""Command line: `python -m kb.cli ingest --limit 150`, `python -m kb.cli backfill-images`, `python -m kb.cli status`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os

from kb.db import connect, init_db, now
from kb.ingestion.pipeline import run_ingestion


def status() -> dict:
    init_db()
    with connect() as conn:
        articles = dict(conn.execute(
            "SELECT SUM(status='active') AS active, SUM(status='removed') AS removed FROM articles").fetchone())
        images = dict(conn.execute(
            "SELECT COUNT(*) AS total, SUM(description IS NOT NULL) AS described FROM images").fetchone())
        chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE active=1").fetchone()["n"]
        queue = {r["status"]: r["n"] for r in conn.execute("SELECT status, COUNT(*) AS n FROM crawl_queue GROUP BY status")}
        last = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    return {"articles": articles, "images": images, "chunks": chunks, "queue": queue,
            "last_run": dict(last) if last else None}


def mark_undescribed_images_for_backfill() -> int:
    """Clear the hash of articles whose screenshots were never described, so the next run reprocesses them."""
    init_db()
    with connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT a.id, a.url, a.lastmod FROM articles a JOIN images i ON i.article_id=a.id "
            "WHERE i.description IS NULL AND a.status='active'").fetchall()
        for r in rows:
            conn.execute("UPDATE articles SET content_hash=NULL WHERE id=?", (r["id"],))
            conn.execute(
                "INSERT INTO crawl_queue(url, article_id, lastmod, status, attempts, updated_at) VALUES(?,?,?,'pending',0,?) "
                "ON CONFLICT(url) DO UPDATE SET status='pending', attempts=0, error=NULL",
                (r["url"], r["id"], r["lastmod"], now()))
    return len(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="kb")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ingest = sub.add_parser("ingest", help="crawl new/changed articles from the sitemap (resumable)")
    default_limit = os.environ.get("KB_MAX_ARTICLES")
    ingest.add_argument("--limit", type=int, default=int(default_limit) if default_limit else None,
                        help="max articles in the knowledge base (default: all, or KB_MAX_ARTICLES)")
    ingest.add_argument("--no-vision", action="store_true", help="skip screenshot understanding")
    sub.add_parser("backfill-images", help="describe screenshots that were skipped earlier")
    sub.add_parser("status", help="show knowledge base counts")
    args = parser.parse_args()

    if args.cmd == "ingest":
        report = asyncio.run(run_ingestion("manual", limit=args.limit, use_vision=not args.no_vision))
        print(json.dumps(report, indent=2))
    elif args.cmd == "backfill-images":
        n = mark_undescribed_images_for_backfill()
        print(f"{n} articles queued for screenshot description")
        with connect() as conn:  # limit = current size, so backfill never pulls in new articles
            known = conn.execute("SELECT COUNT(*) AS n FROM articles WHERE source='helpcenter'").fetchone()["n"]
        report = asyncio.run(run_ingestion("backfill-images", limit=known, use_vision=True))
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(status(), indent=2, default=str))


if __name__ == "__main__":
    main()
