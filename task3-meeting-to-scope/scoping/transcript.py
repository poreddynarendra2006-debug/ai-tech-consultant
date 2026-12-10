"""Long-transcript handling: number every line, split into overlapping sections, keep speakers and timestamps."""

from __future__ import annotations

import re
from dataclasses import dataclass

LINE = re.compile(r"^\[(?P<ts>[\d:]+)\]\s*(?P<speaker>[^:]{1,40}):\s*(?P<text>.+)$")


@dataclass
class Line:
    number: int
    timestamp: str
    speaker: str
    text: str

    def render(self) -> str:
        return f"L{self.number} [{self.timestamp}] {self.speaker}: {self.text}"


def parse(raw: str) -> tuple[list[Line], dict[str, str]]:
    """Returns numbered lines and header metadata (lines starting with '#')."""
    lines: list[Line] = []
    header: dict[str, str] = {}
    for row in raw.splitlines():
        row = row.strip()
        if not row:
            continue
        if row.startswith("#"):
            header.setdefault("title", row.lstrip("# ").strip()) if "Meeting" in row else None
            header.setdefault("notes", "")
            header["notes"] += row.lstrip("# ").strip() + "\n"
            continue
        m = LINE.match(row)
        if m:
            lines.append(Line(len(lines) + 1, m["ts"], m["speaker"].strip(), m["text"].strip()))
        elif lines:  # continuation of the previous speaker's turn
            lines[-1].text += " " + row
        else:
            lines.append(Line(1, "", "Unknown", row))
    return lines, header


def sections(lines: list[Line], max_chars: int, overlap_lines: int = 2) -> list[list[Line]]:
    """Split into sections under max_chars, repeating the last lines of a section at the start of the next,
    so a question and its answer are never separated."""
    out: list[list[Line]] = []
    current: list[Line] = []
    size = 0
    for line in lines:
        length = len(line.render())
        if current and size + length > max_chars:
            out.append(current)
            current = current[-overlap_lines:]
            size = sum(len(x.render()) for x in current)
        current.append(line)
        size += length
    if current:
        out.append(current)
    return out


def render(lines: list[Line]) -> str:
    return "\n".join(line.render() for line in lines)
