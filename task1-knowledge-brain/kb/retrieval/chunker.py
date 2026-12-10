"""Split an article into retrievable chunks.

Rules: split at headings first; keep a section whole if it fits; otherwise pack paragraphs up to
`max_chars` and repeat the last paragraph in the next chunk (overlap) so steps keep their context.
Screenshots are inlined as their description, so text and image evidence are searched together.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kb.ingestion.parser import ParsedArticle


@dataclass
class Chunk:
    idx: int
    heading: str | None
    text: str
    image_indexes: list[int] = field(default_factory=list)


def chunk_article(article: ParsedArticle, image_descriptions: dict[int, str], max_chars: int = 1200) -> list[Chunk]:
    # 1. Group blocks into sections by heading.
    sections: list[tuple[str | None, list[tuple[str, int | None]]]] = [(None, [])]
    for block in article.blocks:
        if block.kind == "heading":
            sections.append((block.text, []))
        elif block.kind == "text":
            sections[-1][1].append((block.text, None))
        else:
            desc = image_descriptions.get(block.image_index or 0, "")
            label = f"[Screenshot {block.image_index}: {desc}]" if desc else f"[Screenshot {block.image_index}]"
            sections[-1][1].append((label, block.image_index))

    # 2. Pack each section into chunks.
    chunks: list[Chunk] = []
    for heading, paras in sections:
        if not paras:
            continue
        current: list[tuple[str, int | None]] = []
        size = 0
        for para in paras:
            if current and size + len(para[0]) > max_chars:
                chunks.append(_make(len(chunks), article.title, heading, current))
                current = [current[-1]] if len(current[-1][0]) < max_chars // 2 else []  # overlap
                size = sum(len(p[0]) for p in current)
            current.append(para)
            size += len(para[0])
        if current:
            chunks.append(_make(len(chunks), article.title, heading, current))
    return chunks


def _make(idx: int, title: str, heading: str | None, paras: list[tuple[str, int | None]]) -> Chunk:
    header = f"{title} > {heading}" if heading else title
    body = "\n".join(p[0] for p in paras)
    images = [p[1] for p in paras if p[1] is not None]
    return Chunk(idx=idx, heading=heading, text=f"{header}\n{body}", image_indexes=images)
