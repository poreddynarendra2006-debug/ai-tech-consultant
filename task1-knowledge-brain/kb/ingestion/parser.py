"""Turn one help-center HTML page into clean, ordered blocks: headings, text and images.

Only the article body is kept (no menus, banners, footers or promo images), and every image keeps
its position and the text around it, because a screenshot is only useful next to its instructions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Literal

from bs4 import BeautifulSoup, NavigableString, Tag

BLOCK_TAGS = {"p", "div", "li", "tr", "pre", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol"}
HEADING_TAGS = {"h2", "h3", "h4", "h5", "h6"}
IMG_MARK = "\u0000IMG{}\u0000"
IMG_RE = re.compile("\u0000IMG(\\d+)\u0000")
SKIP_IMAGE_HOSTS = ("countdownmail.com", "wp-content/uploads")  # timers and marketing banners


@dataclass
class Block:
    kind: Literal["heading", "text", "image"]
    text: str = ""
    image_index: int | None = None


@dataclass
class ParsedImage:
    index: int
    url: str
    context: str  # nearby text, so the vision model and retrieval know what the screenshot is about


@dataclass
class ParsedArticle:
    article_id: int
    url: str
    title: str
    category: str | None
    folder: str | None
    blocks: list[Block] = field(default_factory=list)
    images: list[ParsedImage] = field(default_factory=list)

    @property
    def body_text(self) -> str:
        parts: list[str] = []
        for b in self.blocks:
            if b.kind == "heading":
                parts.append(f"## {b.text}")
            elif b.kind == "text":
                parts.append(b.text)
            else:
                parts.append(f"[Screenshot {b.image_index}]")
        return "\n".join(parts)

    @property
    def content_hash(self) -> str:
        """Changes when the text or the set of screenshots changes; used to skip unchanged pages."""
        h = hashlib.sha256(self.title.encode())
        h.update(self.body_text.encode())
        for img in self.images:
            h.update(img.url.split("?")[0].encode())
        return h.hexdigest()


class ParseError(Exception):
    pass


def _clean(text: str) -> str:
    return re.sub(r"[ \t ​]+", " ", text).strip()


def parse_article(html: str, url: str, article_id: int) -> ParsedArticle:
    soup = BeautifulSoup(html, "lxml")
    body = soup.select_one("article#article-body") or soup.select_one("article.article-body")
    if body is None:
        raise ParseError("article body not found")

    title_el = body.select_one("h1.post-title") or soup.find("h1")
    title = _clean(title_el.get_text(" ")) if title_el else url
    crumbs = [_clean(a.get_text(" ")) for a in soup.select(".breadcrumb a")]
    category = crumbs[1].removeprefix("Section:").strip() if len(crumbs) > 2 else None
    folder = crumbs[2] if len(crumbs) > 3 else None

    for el in body.select("h1.post-title, p.the-article-link, script, style, video, iframe"):
        el.decompose()

    # Replace images with markers so we keep their exact position in the text.
    images: list[ParsedImage] = []
    for img in body.find_all("img"):
        src = (img.get("src") or "").strip()
        if not src or src.startswith("data:") or any(s in src for s in SKIP_IMAGE_HOSTS):
            img.decompose()
            continue
        index = len(images) + 1
        images.append(ParsedImage(index=index, url=src, context=""))
        img.replace_with(NavigableString("\n" + IMG_MARK.format(index) + "\n"))

    # Mark headings and list items, then add line breaks after block elements.
    for tag in body.find_all(True):
        if not isinstance(tag, Tag):
            continue
        if tag.name in HEADING_TAGS:
            tag.insert(0, NavigableString("\n\u0001"))
        elif tag.name == "li":
            tag.insert(0, NavigableString("\n- "))
        elif tag.name in ("td", "th"):
            tag.append(NavigableString(" | "))
        if tag.name in BLOCK_TAGS or tag.name == "br":
            tag.append(NavigableString("\n"))

    raw = body.get_text("")
    blocks: list[Block] = []
    for line in raw.split("\n"):
        line = _clean(line)
        if not line or line == "-":
            continue
        img_match = IMG_RE.fullmatch(line)
        if img_match:
            blocks.append(Block(kind="image", image_index=int(img_match.group(1))))
        elif line.startswith("\u0001"):
            heading = _clean(line.lstrip("\u0001"))
            if heading:
                blocks.append(Block(kind="heading", text=heading))
        else:
            blocks.append(Block(kind="text", text=line))

    article = ParsedArticle(article_id, url, title, category, folder, blocks, images)
    _attach_image_context(article)
    return article


def _attach_image_context(article: ParsedArticle, chars: int = 300) -> None:
    by_index = {img.index: img for img in article.images}
    for pos, block in enumerate(article.blocks):
        if block.kind != "image" or block.image_index not in by_index:
            continue
        before = " ".join(b.text for b in article.blocks[max(0, pos - 3) : pos] if b.kind != "image")
        after = " ".join(b.text for b in article.blocks[pos + 1 : pos + 3] if b.kind != "image")
        by_index[block.image_index].context = f"{before[-chars:]} [SCREENSHOT] {after[:chars]}".strip()
