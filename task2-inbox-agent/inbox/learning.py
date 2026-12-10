"""Learning from human edits without retraining a model.

1. Every review is stored (draft, final text, edit ratio, reason, prompt version).
2. `propose_version` turns recurring corrections into a short list of house-style rules and saves them as a NEW,
   inactive prompt version (draft_v2, draft_v3, ...), linked to its parent.
3. The new version is run on the fixed eval set; it is activated only if it scores at least as well.
4. `activate(parent)` rolls back. Edit rate per prompt version shows whether the agent got better or worse.
"""

from __future__ import annotations

import re
from statistics import mean

from pydantic import BaseModel, Field

from inbox import config
from inbox.db import connect, now
from inbox.llm import Usage, structured


class StyleRules(BaseModel):
    rules: list[str] = Field(description="At most 8 short, concrete rules a writer can follow")


def active_version() -> str:
    with connect() as conn:
        row = conn.execute("SELECT version FROM prompt_versions WHERE active=1").fetchone()
    return row["version"] if row else "draft_v1"


def style_rules(version: str) -> str:
    with connect() as conn:
        row = conn.execute("SELECT style_rules FROM prompt_versions WHERE version=?", (version,)).fetchone()
    return row["style_rules"] if row else ""


def edited_reviews(limit: int = 30) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT r.category, r.action, r.reason, r.final_text, r.edit_ratio, d.reply AS draft FROM reviews r "
            "JOIN drafts d ON d.id=r.draft_id WHERE r.action IN ('edit','reject') ORDER BY r.id DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def _offline_rules(edits: list[dict]) -> list[str]:
    rules = []
    shorter = [len(e["final_text"]) / max(1, len(e["draft"])) for e in edits]
    if shorter and mean(shorter) < 0.85:
        words = int(mean(len(e["final_text"].split()) for e in edits))
        rules.append(f"Keep replies short: about {words} words or fewer.")
    removed = [s for e in edits for s in re.split(r"(?<=[.!?])\s+", e["draft"]) if s and s not in e["final_text"]]
    common = {s for s in removed if removed.count(s) >= 2 and len(s) < 160}
    rules += [f'Do not write: "{s.strip()}"' for s in sorted(common)[:4]]
    reasons = [e["reason"] for e in edits if e.get("reason")]
    rules += [f"Reviewer note: {r}" for r in dict.fromkeys(reasons)][:3]
    return rules[:8]


async def propose_version(min_edits: int = 3) -> dict:
    edits = edited_reviews()
    if len(edits) < min_edits:
        raise ValueError(f"need at least {min_edits} edited or rejected drafts, have {len(edits)}")
    parent = active_version()
    if config.use_claude():
        examples = "\n\n".join(
            f"<example category=\"{e['category']}\" reason=\"{e.get('reason') or ''}\">\n<draft>{e['draft']}</draft>\n"
            f"<sent>{e['final_text']}</sent>\n</example>" for e in edits)
        system = ("You improve an email-drafting assistant. Compare each AI draft with what the human actually sent. "
                  "Find corrections that repeat across examples and write them as short, concrete style rules. "
                  "Ignore one-off factual fixes. Never write rules that allow promising refunds, prices or dates.")
        rules = (await structured(config.LEARN_MODEL, system, examples, StyleRules, Usage(), effort="medium")).rules
    else:
        rules = _offline_rules(edits)
    with connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM prompt_versions").fetchone()[0] + 1
        version = f"draft_v{n}"
        conn.execute("INSERT INTO prompt_versions(version, parent, style_rules, reason, active, created_at) VALUES(?,?,?,?,0,?)",
                     (version, parent, "\n".join(f"- {r}" for r in rules), f"learned from {len(edits)} edits", now()))
    return {"version": version, "parent": parent, "rules": rules}


def activate(version: str, eval_score: float | None = None) -> None:
    with connect() as conn:
        if not conn.execute("SELECT 1 FROM prompt_versions WHERE version=?", (version,)).fetchone():
            raise KeyError(version)
        conn.execute("UPDATE prompt_versions SET active = (version = ?)", (version,))
        if eval_score is not None:
            conn.execute("UPDATE prompt_versions SET eval_score=? WHERE version=?", (eval_score, version))


def versions() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT p.*, COUNT(r.id) AS reviews, AVG(CASE WHEN r.unchanged=1 THEN 0.0 ELSE 1.0 END) AS edit_rate, "
            "AVG(r.edit_ratio) AS avg_edit_ratio FROM prompt_versions p LEFT JOIN reviews r ON r.prompt_version=p.version "
            "GROUP BY p.version ORDER BY p.created_at").fetchall()
    return [dict(r) for r in rows]
