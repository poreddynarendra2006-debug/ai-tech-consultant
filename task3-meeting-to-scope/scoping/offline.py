"""Offline fallbacks (no API key): simple rules that keep the whole workflow testable.
They are deliberately basic and are the baseline the Claude agents are compared against in EVALS.md.
"""

from __future__ import annotations

import re

from scoping.models import (Deliverable, Estimate, EstimateTask, Feasibility, MergedRequirements, Requirement, Scope)
from scoping.transcript import Line

NEED = re.compile(r"\b(we want|we need|we'd like|need|must|nice to have|want to add|should|drop|remove|add a|can members)\b", re.I)
VAGUE = re.compile(r"\b(maybe|not sure|let me think|hmm|i don't know)\b", re.I)
LATER = re.compile(r"\b(nice to have|later|not a must|next year|not this phase)\b", re.I)
DROP = re.compile(r"\b(drop|remove|no longer|don't want)\b", re.I)
CONSTRAINT = re.compile(r"\b(lakh|budget|rupees|deadline|by \d+|january|february|march|december|launch)\b", re.I)
STOP = {"the", "a", "an", "and", "or", "to", "we", "for", "of", "on", "in", "is", "it", "be", "that", "this", "with", "our",
        "they", "want", "need", "would", "like", "also", "should", "yes", "so", "can"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}


def _similar(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(1, len(wa | wb))


def analyse(lines: list[Line], baseline: list[dict] | None) -> MergedRequirements:
    consultant = lines[0].speaker if lines else ""
    reqs: list[Requirement] = []
    removed: list[str] = []
    constraints, open_q, decisions = [], [], []
    new_n = 0
    for line in lines:
        if line.speaker == consultant:
            continue
        text = line.text
        if CONSTRAINT.search(text):
            constraints.append(f"L{line.number}: {text}")
        if VAGUE.search(text) and "?" not in text:
            open_q.append(f"L{line.number}: {text}")
        if not NEED.search(text):
            continue
        if baseline and DROP.search(text):
            match = max(baseline, key=lambda b: _similar(text, b["title"] + " " + b["description"]), default=None)
            if match and _similar(text, match["title"] + " " + match["description"]) > 0.08:
                removed.append(match["id"])
                decisions.append(f"Removed {match['id']} ({match['title']}): L{line.number}")
                continue
        title = " ".join(text.split()[:9]).rstrip(".,")
        rid = None
        if baseline:
            match = max(baseline, key=lambda b: _similar(text, b["description"]), default=None)
            if match and _similar(text, match["description"]) > 0.3:
                rid = match["id"]
        if rid is None:
            if baseline:
                new_n += 1
                rid = f"NEW-{new_n}"
            else:
                rid = f"REQ-{len(reqs) + 1:03d}"
        reqs.append(Requirement(
            id=rid, title=title, description=text,
            priority="could" if LATER.search(text) else ("must" if re.search(r"\bmust\b", text, re.I) else "should"),
            status="unclear" if VAGUE.search(text) else "confirmed", origin="explicit",
            source_lines=[line.number], quote=text[:160]))
    deadline = next((c for c in constraints if re.search(r"january|february|march|december|by \d+", c, re.I)), "not agreed")
    budget = next((c for c in constraints if re.search(r"lakh|budget|rupees", c, re.I)), "not discussed")
    return MergedRequirements(requirements=reqs, decisions=decisions, constraints=constraints, open_questions=open_q,
                              client_commitments=[], removed_ids=sorted(set(removed)), deadline=deadline, budget=budget)


def feasibility(req: Requirement, kb: dict, urls: list[str]) -> Feasibility:
    top = max((s["relevance"] for s in kb.get("sources", [])), default=0)
    if kb["status"] == "answered" and top >= 0.78:
        verdict, why = "existing_configuration", "Help center describes a built-in feature for this."
    elif kb["status"] in ("answered", "partial"):
        verdict, why = "existing_with_limitation", "Help center covers part of this; the rest may need custom work."
    else:
        verdict, why = "needs_clarification", "No clear help-center evidence."
    return Feasibility(requirement_id=req.id, verdict=verdict, explanation=f"(offline rule) {why}", kb_sources=urls)


def scope(merged: MergedRequirements, feas: list[Feasibility]) -> Scope:
    verdict = {f.requirement_id: f.verdict for f in feas}
    deliverables, exclusions, open_q = [], [], list(merged.open_questions)
    for r in merged.requirements:
        if r.status != "confirmed":
            open_q.append(f"{r.id}: {r.title} (status {r.status})")
        elif r.priority == "could":
            exclusions.append(f"{r.id}: {r.title} - deferred to a later phase")
        else:
            how = verdict.get(r.id, "needs_clarification").replace("_", " ")
            deliverables.append(Deliverable(id=f"D-{len(deliverables) + 1}", title=r.title, requirement_ids=[r.id],
                                            description=f"{r.description} (feasibility: {how})",
                                            acceptance_criteria=[f"Client confirms: {r.title}", "Works on mobile and desktop"]))
    return Scope(objective="Deliver the confirmed requirements from the client meeting.",
                 current_problem="See requirements captured in the meeting.", deliverables=deliverables,
                 exclusions=exclusions, assumptions=["Estimates assume the Brilliant Directories hosted platform."],
                 dependencies=[], client_responsibilities=merged.client_commitments, open_questions=open_q,
                 risks=["Offline mode: scope generated by simple rules, review carefully."])


HOURS = {"existing_configuration": (1, 2, 4), "existing_with_limitation": (4, 8, 12),
         "custom_development": (10, 16, 28), "needs_clarification": (4, 10, 20)}


def estimate(sc: Scope, feas: list[Feasibility]) -> Estimate:
    verdict = {f.requirement_id: f.verdict for f in feas}
    tasks = []
    for d in sc.deliverables:
        v = verdict.get(d.requirement_ids[0], "needs_clarification") if d.requirement_ids else "needs_clarification"
        lo, mid, hi = HOURS[v]
        tasks.append(EstimateTask(deliverable_id=d.id, name=f"Build: {d.title}", hours_low=lo, hours_likely=mid,
                                  hours_high=hi, reasoning=f"offline rule for {v}"))
        tasks.append(EstimateTask(deliverable_id=d.id, name=f"Test: {d.title}", hours_low=1, hours_likely=1.5,
                                  hours_high=3, reasoning="testing and client acceptance"))
    return Estimate(tasks=tasks, confidence="low", assumptions=["Offline rule-based estimate; a developer must review."])


def proposal(client: str, merged: MergedRequirements, sc: Scope, est: Estimate, totals: dict) -> str:
    lines = [f"# Proposal for {client}", "", "_Draft generated in offline mode. Review before sending._", "",
             "## What we heard"] + [f"- {r.id}: {r.description}" for r in merged.requirements] + [
             "", "## Proposed solution"]
    for d in sc.deliverables:
        lines += [f"### {d.id} {d.title}", d.description] + [f"- Acceptance: {c}" for c in d.acceptance_criteria]
    lines += ["", "## Not included"] + [f"- {x}" for x in sc.exclusions or ["Nothing excluded"]]
    lines += ["", "## Investment",
              f"Estimated {totals['hours_likely']} hours (range {totals['hours_low']}-{totals['hours_high']}), "
              f"about {totals['currency']} {totals['price_likely']:,.0f}.",
              "", f"## Timeline\nTarget: {merged.deadline}", "", "## Open questions"] + [f"- {q}" for q in sc.open_questions]
    return "\n".join(lines)

