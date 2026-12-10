"""Read the sitemap and keep only article pages (folders and category pages hold no answers)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from lxml import etree

NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
ARTICLE_ID = re.compile(r"/support/solutions/articles/(\d+)")


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    article_id: int
    lastmod: str | None


def parse_sitemap(xml_bytes: bytes, marker: str = "/support/solutions/articles/") -> list[SitemapEntry]:
    root = etree.fromstring(xml_bytes)
    entries: list[SitemapEntry] = []
    seen: set[int] = set()
    for url_el in root.findall("sm:url", NS):
        loc = (url_el.findtext("sm:loc", namespaces=NS) or "").strip()
        if marker not in loc:
            continue
        match = ARTICLE_ID.search(loc)
        if not match:
            continue
        article_id = int(match.group(1))
        if article_id in seen:
            continue
        seen.add(article_id)
        lastmod = url_el.findtext("sm:lastmod", namespaces=NS)
        entries.append(SitemapEntry(url=loc, article_id=article_id, lastmod=lastmod.strip() if lastmod else None))
    return entries
