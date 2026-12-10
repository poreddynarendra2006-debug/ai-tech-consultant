"""The 20-in-a-row rule, made auditable.

- "Same kind" = same category (how_to, troubleshooting, ...). Categories in NEVER_AUTONOMOUS can never qualify.
- "Without changing" = the sent text equals the draft after normalising whitespace and case. Clicking approve is not
  enough: we compare the actual text. A draft that failed a guardrail never counts.
- Any edit, rejection, guardrail failure or a flagged auto-sent email resets the streak to 0 and switches autonomy off.
- Reaching the streak only makes a category *eligible*; a human switches it on (controlled trial) and can switch it off.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from inbox import config
from inbox.db import connect, now


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def edit_ratio(draft: str, final: str) -> float:
    return round(1 - SequenceMatcher(None, normalise(draft), normalise(final)).ratio(), 4)


def _row(conn, category: str):
    conn.execute("INSERT OR IGNORE INTO autonomy(category, updated_at) VALUES(?, ?)", (category, now()))
    return conn.execute("SELECT * FROM autonomy WHERE category=?", (category,)).fetchone()


def _log(conn, category: str, event: str, detail: str = "") -> None:
    conn.execute("INSERT INTO autonomy_log(category, event, detail, created_at) VALUES(?,?,?,?)",
                 (category, event, detail, now()))


def record_outcome(category: str, unchanged: bool, detail: str) -> dict:
    with connect() as conn:
        row = _row(conn, category)
        if unchanged:
            streak = row["streak"] + 1
            eligible = int(streak >= config.AUTONOMY_STREAK and category not in config.NEVER_AUTONOMOUS)
            conn.execute("UPDATE autonomy SET streak=?, eligible=?, updated_at=? WHERE category=?",
                         (streak, eligible, now(), category))
            if eligible and not row["eligible"]:
                _log(conn, category, "eligible", f"{streak} unchanged drafts in a row")
        else:
            if row["enabled"]:
                _log(conn, category, "disabled", f"quality drop: {detail}")
            if row["streak"]:
                _log(conn, category, "streak_reset", f"from {row['streak']}: {detail}")
            conn.execute("UPDATE autonomy SET streak=0, eligible=0, enabled=0, updated_at=? WHERE category=?",
                         (now(), category))
        return dict(_row(conn, category))


def set_enabled(category: str, enabled: bool, who: str) -> dict:
    with connect() as conn:
        row = _row(conn, category)
        if enabled and not row["eligible"]:
            raise PermissionError(f"{category} is not eligible ({row['streak']}/{config.AUTONOMY_STREAK} unchanged in a row)")
        conn.execute("UPDATE autonomy SET enabled=?, updated_at=? WHERE category=?", (int(enabled), now(), category))
        _log(conn, category, "enabled" if enabled else "disabled", f"by {who}")
        return dict(_row(conn, category))


def can_send_alone(category: str, risk: str, needs_human: bool, flags: list[str]) -> bool:
    if needs_human or flags or risk != "low" or category in config.NEVER_AUTONOMOUS:
        return False
    with connect() as conn:
        row = _row(conn, category)
    return bool(row["enabled"] and row["eligible"])


def state() -> dict:
    with connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM autonomy ORDER BY category")]
        log = [dict(r) for r in conn.execute("SELECT * FROM autonomy_log ORDER BY id DESC LIMIT 50")]
    return {"threshold": config.AUTONOMY_STREAK, "never_autonomous": sorted(config.NEVER_AUTONOMOUS),
            "categories": rows, "log": log}
