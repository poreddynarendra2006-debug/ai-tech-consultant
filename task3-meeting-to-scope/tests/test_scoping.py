import asyncio

import pytest

from scoping import agents, changes, clients, config, service, transcript
from scoping.models import MergedRequirements, Requirement

FOLDER = config.ROOT / "transcripts"


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "scope.sqlite")
    monkeypatch.setattr(config, "LLM_MODE", "offline")

    async def fake_kb(question):
        q = question.lower()
        if "filter" in q or "search" in q or "radius" in q:
            return {"status": "answered", "answer": "Search filters are configured in Settings [1].",
                    "sources": [{"title": "Search settings", "url": "https://help/search", "relevance": 0.82}]}
        return {"status": "insufficient_evidence", "answer": "", "sources": []}
    monkeypatch.setattr(agents, "ask_kb", fake_kb)
    service.init_db()


def run(coro):
    return asyncio.run(coro)


def test_transcript_parsing_numbers_lines_and_splits_with_overlap():
    lines, _ = transcript.parse((FOLDER / "meeting_a_website.txt").read_text(encoding="utf-8"))
    assert lines[0].number == 1 and lines[0].speaker == "Narendra"
    parts = transcript.sections(lines, max_chars=1500, overlap_lines=2)
    assert len(parts) > 2
    assert parts[1][0].number == parts[0][-2].number  # overlap keeps question + answer together


def test_full_flow_follow_up_requires_approved_baseline_and_reports_changes():
    project_a, _ = service.load_samples()
    meetings = service.projects()[0]["meetings"]
    first, follow = meetings[0]["id"], meetings[1]["id"]

    with pytest.raises(service.NotApproved):
        run(service.run_meeting(follow))  # no approved baseline yet

    r1 = run(service.run_meeting(first))
    reqs = r1["artifacts"]["requirements"]["requirements"]
    assert len(reqs) >= 5 and all(r["source_lines"] for r in reqs)
    assert r1["artifacts"]["estimate"]["tasks"] and r1["artifacts"]["proposal"].startswith("# Proposal")

    with pytest.raises(service.NotApproved):
        service.export_proposal(r1["id"])  # nothing leaves before approval
    note = "reviewed" if r1["artifacts"]["review_issues"] else None
    service.approve(r1["id"], "consultant", note)
    assert service.export_proposal(r1["id"])

    r2 = run(service.run_meeting(follow))
    report = r2["artifacts"]["change_report"]
    assert r2["baseline_run_id"] == r1["id"]
    assert report["added"] and all(a["out_of_scope"] for a in report["added"])
    assert report["removed"], "dropping the price filter should be detected"


def test_change_report_compares_ids_priority_and_deadline():
    base = [Requirement(id="REQ-001", title="Radius search", description="Search within 10, 25, 50 km", priority="must",
                        status="confirmed", origin="explicit", source_lines=[1], quote="q").model_dump(),
            Requirement(id="REQ-002", title="Price filter", description="Filter by price level", priority="must",
                        status="confirmed", origin="explicit", source_lines=[2], quote="q").model_dump()]
    new = MergedRequirements(
        requirements=[Requirement(id="REQ-001", title="Radius search", description="Search within 10, 25, 50 km",
                                  priority="should", status="confirmed", origin="explicit", source_lines=[3], quote="q"),
                      Requirement(id="NEW-1", title="Availability filter", description="Available this week toggle",
                                  priority="must", status="confirmed", origin="explicit", source_lines=[4], quote="q")],
        decisions=[], constraints=[], open_questions=[], client_commitments=[], removed_ids=["REQ-002"],
        deadline="10 January", budget="1.5 lakh")
    rep = changes.change_report(base, new, {"REQ-001": 10, "REQ-002": 6}, {"REQ-001": 10, "NEW-1": 12}, "15 January")
    assert [a["id"] for a in rep["added"]] == ["NEW-1"]
    assert [r["id"] for r in rep["removed"]] == ["REQ-002"]
    assert rep["modified"][0]["changes"] == ["priority must -> should"]
    assert rep["deadline"]["changed"] and rep["hours"]["delta"] == 6


def test_review_flags_uncovered_requirement_and_bad_hours():
    from scoping.models import Deliverable, Estimate, EstimateTask, Scope
    merged = MergedRequirements(
        requirements=[Requirement(id="REQ-001", title="Radius search", description="d", priority="must", status="confirmed",
                                  origin="explicit", source_lines=[1], quote="q")],
        decisions=[], constraints=[], open_questions=[], client_commitments=[], deadline="x", budget="y")
    scope = Scope(objective="o", current_problem="p", deliverables=[Deliverable(id="D-1", title="Other", requirement_ids=[],
                  description="d", acceptance_criteria=[])], exclusions=[], assumptions=[], dependencies=[],
                  client_responsibilities=[], open_questions=[], risks=[])
    est = Estimate(tasks=[EstimateTask(deliverable_id="D-1", name="t", hours_low=5, hours_likely=2, hours_high=1, reasoning="r")],
                   confidence="low", assumptions=[])
    issues = agents.review(merged, scope, est)
    assert any("REQ-001" in i for i in issues) and any("acceptance" in i for i in issues)
    assert any("inconsistent hours" in i for i in issues)


def test_knowledge_service_down_marks_feasibility_for_manual_check(monkeypatch):
    async def down(q):
        raise clients.KnowledgeUnavailable("ConnectError")
    monkeypatch.setattr(agents, "ask_kb", down)
    req = Requirement(id="REQ-001", title="Radius search", description="d", priority="must", status="confirmed",
                      origin="explicit", source_lines=[1], quote="q")
    [f] = run(agents.check_feasibility([req], clients.Usage()))
    assert f.verdict == "needs_clarification" and "unavailable" in f.explanation
