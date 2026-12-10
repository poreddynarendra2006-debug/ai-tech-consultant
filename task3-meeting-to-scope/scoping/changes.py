"""Compare a follow-up meeting against the APPROVED baseline (never against an unapproved draft).

Matching uses stable requirement ids: the follow-up analyst reuses baseline ids for the same need, and gives NEW-n ids
to anything that was not in the baseline. Anything new is flagged as outside the agreed scope (quote extra).
"""

from __future__ import annotations

from difflib import SequenceMatcher

from scoping.models import MergedRequirements, Requirement


def carry_over(merged: MergedRequirements, baseline: list[dict]) -> tuple[MergedRequirements, list[str]]:
    """Baseline items the follow-up did not mention and did not remove stay in scope (flagged as 'not re-confirmed')."""
    present = {r.id for r in merged.requirements} | set(merged.removed_ids)
    carried = []
    for b in baseline:
        if b["id"] not in present:
            merged.requirements.append(Requirement(**b))
            carried.append(b["id"])
    return merged, carried


def _changed(old: dict, new: Requirement) -> list[str]:
    what = []
    if old["priority"] != new.priority:
        what.append(f"priority {old['priority']} -> {new.priority}")
    if old["status"] != new.status:
        what.append(f"status {old['status']} -> {new.status}")
    if SequenceMatcher(None, old["description"].lower(), new.description.lower()).ratio() < 0.6:
        what.append("description changed")
    return what


def change_report(baseline: list[dict], merged: MergedRequirements, baseline_hours: dict[str, float],
                  new_hours: dict[str, float], baseline_deadline: str) -> dict:
    base = {b["id"]: b for b in baseline}
    added, modified, unchanged = [], [], []
    for r in merged.requirements:
        if r.id not in base:
            added.append({"id": r.id, "title": r.title, "quote": r.quote, "source_lines": r.source_lines,
                          "out_of_scope": True, "note": "Not in the approved scope: quote separately or agree a change"})
        else:
            diffs = _changed(base[r.id], r)
            (modified if diffs else unchanged).append({"id": r.id, "title": r.title, "changes": diffs, "quote": r.quote})
    removed = [{"id": rid, "title": base[rid]["title"]} for rid in merged.removed_ids if rid in base]
    old_total, new_total = sum(baseline_hours.values()), sum(new_hours.values())
    return {
        "added": added, "modified": modified, "removed": removed, "unchanged": [u["id"] for u in unchanged],
        "deadline": {"before": baseline_deadline, "after": merged.deadline,
                     "changed": baseline_deadline.strip().lower() != merged.deadline.strip().lower()},
        "hours": {"before": round(old_total, 1), "after": round(new_total, 1), "delta": round(new_total - old_total, 1)},
        "out_of_scope_count": len(added),
    }
