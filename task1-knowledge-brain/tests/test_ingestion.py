from pathlib import Path

from kb.db import connect
from kb.ingestion.parser import parse_article
from kb.ingestion.pipeline import plan
from kb.ingestion.sitemap import SitemapEntry, parse_sitemap
from kb.retrieval.chunker import chunk_article
from kb.store import upsert_article

FIX = Path(__file__).parent / "fixtures"


def load(name: str, article_id: int):
    return parse_article((FIX / name).read_text(encoding="utf-8"), f"https://x/{article_id}", article_id)


def test_parser_keeps_body_structure_and_screenshots():
    a = load("article_with_headings.html", 12000028489)
    assert a.title.startswith("How To Change The Name")
    assert a.category == "My Content" and a.folder == "Edit Post Settings"
    headings = [b.text for b in a.blocks if b.kind == "heading"]
    assert "URL Permalink" in headings
    assert len(a.images) == 5
    assert "URL Permalink" in a.images[1].context  # screenshot keeps its surrounding text
    assert "Link:" not in a.body_text and "Submit a Ticket" not in a.body_text  # no page chrome


def test_parser_drops_promo_images():
    a = load("article_simple.html", 5000682658)
    assert len(a.images) == 1 and "freshdesk" in a.images[0].url


def test_content_hash_is_stable():
    assert load("article_simple.html", 1).content_hash == load("article_simple.html", 1).content_hash


def test_chunker_splits_by_heading_and_inlines_screenshot_descriptions():
    a = load("article_with_headings.html", 12000028489)
    chunks = chunk_article(a, {2: "General Settings tab with the URL Permalink field"}, max_chars=1200)
    assert any(c.heading == "URL Permalink" for c in chunks)
    permalink = next(c for c in chunks if c.heading == "URL Permalink")
    assert "General Settings tab with the URL Permalink field" in permalink.text
    assert permalink.image_indexes == [2]
    assert all(c.text.startswith(a.title) for c in chunks)


def test_chunker_respects_size_with_overlap():
    a = load("article_with_headings.html", 12000028489)
    chunks = chunk_article(a, {}, max_chars=200)
    assert len(chunks) > 5


def test_sitemap_keeps_only_articles():
    xml = b"""<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://s/support/solutions/123</loc></url>
      <url><loc>https://s/support/solutions/articles/42-how-to</loc><lastmod>2026-01-01</lastmod></url>
      <url><loc>https://s/support/solutions/folders/9</loc></url></urlset>"""
    assert parse_sitemap(xml) == [SitemapEntry("https://s/support/solutions/articles/42-how-to", 42, "2026-01-01")]


def _known(article_id: int, lastmod: str) -> None:
    with connect() as conn:
        upsert_article(conn, article_id=article_id, url=f"u{article_id}", title="t", category=None, folder=None,
                       lastmod=lastmod, content_hash="h", body_text="b")


def test_plan_finds_new_changed_and_removed():
    _known(1, "old")
    _known(2, "same")
    _known(3, "gone")
    entries = [SitemapEntry("u1", 1, "new"), SitemapEntry("u2", 2, "same"), SitemapEntry("u4", 4, "x")]
    to_fetch, to_remove, _ = plan(entries, limit=None)
    assert sorted(e.article_id for e in to_fetch) == [1, 4]
    assert to_remove == [3]


def test_plan_does_not_wipe_knowledge_when_sitemap_looks_broken():
    for i in range(10):
        _known(i, "x")
    _, to_remove, note = plan([SitemapEntry("u0", 0, "x")], limit=None)
    assert to_remove == [] and "incomplete" in note


def test_same_screenshot_twice_in_one_article_is_stored_once():
    from kb.store import replace_images
    with connect() as conn:
        ids = replace_images(conn, 7, [{"url": "https://img/a.png", "position": 1}, {"url": "https://img/a.png", "position": 2}])
        assert ids[1] == ids[2]
        assert conn.execute("SELECT COUNT(*) FROM images WHERE article_id=7").fetchone()[0] == 1
