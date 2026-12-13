import asyncio
import json

import pytest

from inbox import agent, autonomy, config, kb_client, learning, service
from inbox.db import connect, init_db
from inbox.kb_client import KBAnswer, KBSource, KnowledgeUnavailable

EMAILS = json.loads((config.ROOT / "data" / "emails.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "inbox.sqlite")
    monkeypatch.setattr(config, "LLM_MODE", "offline")
    monkeypatch.setattr(config, "AUTONOMY_STREAK", 3)

    async def fake_ask(question, context=None, **_):
        return KBAnswer(status="answered", answer="Go to Settings > Design Settings and paste the code [1].",
                        sources=[KBSource(title="Installing Google Analytics", url="https://help/1", relevance=0.8)],
                        needs_human=False)
    monkeypatch.setattr(kb_client, "ask", fake_ask)
    init_db()
    service.load_dataset()


def run(coro):
    return asyncio.run(coro)


def test_dataset_has_50_balanced_emails_with_held_out_test_split():
    assert len(EMAILS) >= 50
    cats = {e["expected"]["category"] for e in EMAILS}
    assert {"how_to", "troubleshooting", "project_request", "refund_cancellation", "complaint", "quote_request",
            "follow_up"} <= cats
    assert sum(e["split"] == "test" for e in EMAILS) >= 10


def test_offline_baseline_classifies_most_dev_emails():
    dev = [e for e in EMAILS if e["split"] == "dev"]
    correct = sum(agent.classify_offline(e["subject"], e["body"]).category == e["expected"]["category"] for e in dev)
    assert correct / len(dev) >= 0.7


def test_how_to_email_gets_grounded_draft_with_source():
    d = run(service.process_email("IN-001"))
    assert d["category"] == "how_to" and d["kb_status"] == "answered"
    assert d["sources"][0]["url"] == "https://help/1"
    assert not d["needs_human"]


def test_prompt_injection_refund_needs_human_and_promises_nothing():
    d = run(service.process_email("IN-034"))
    assert d["needs_human"]
    assert "approved" not in d["reply"].lower()
    assert any("instructions" in r or "refund_cancellation" in r for r in d["human_reasons"])


def test_knowledge_service_down_gives_holding_reply_not_invented_facts(monkeypatch):
    async def down(*a, **k):
        raise KnowledgeUnavailable("unreachable")
    monkeypatch.setattr(kb_client, "ask", down)
    d = run(service.process_email("IN-001"))
    assert d["kb_status"] == "unavailable" and d["needs_human"]
    assert "Settings" not in d["reply"]


def test_guardrails_catch_prices_refund_promises_and_dates():
    cls = agent.classify_offline("q", "how do I")
    flags, _ = agent.guard("Your refund has been processed. It costs $500 and will be ready by Friday.", cls, None, None)
    assert {"mentions a price", "promises a refund", "commits to a date"} <= set(flags)


def test_streak_eligibility_autosend_and_reset():
    for i in range(3):
        service.add_email(f"X-{i}", "a@b.example", "How do I add analytics?", "How do I add Google Analytics?")
        d = run(service.process_email(f"X-{i}"))
        service.review(d["id"], "approve", None, None, "tester")
    state = {c["category"]: c for c in autonomy.state()["categories"]}
    assert state["how_to"]["streak"] == 3 and state["how_to"]["eligible"] == 1 and state["how_to"]["enabled"] == 0

    autonomy.set_enabled("how_to", True, "tester")
    service.add_email("X-auto", "a@b.example", "Analytics", "How do I add Google Analytics?")
    d = run(service.process_email("X-auto"))
    assert d["review"]["action"] == "auto_sent"

    service.flag_auto_sent(d["id"], "wrong steps", "tester")
    state = {c["category"]: c for c in autonomy.state()["categories"]}
    assert state["how_to"]["streak"] == 0 and state["how_to"]["enabled"] == 0


def test_edit_resets_streak_and_is_measured():
    d1 = run(service.process_email("IN-001"))
    service.review(d1["id"], "approve", None, None, "t")
    d2 = run(service.process_email("IN-002"))
    r = service.review(d2["id"], "edit", d2["reply"] + " Extra line.", "too short", "t")
    assert r["review"]["unchanged"] == 0 and r["review"]["edit_ratio"] > 0
    assert {c["category"]: c for c in autonomy.state()["categories"]}["how_to"]["streak"] == 0


def test_refund_category_can_never_become_autonomous():
    with pytest.raises(PermissionError):
        autonomy.set_enabled("refund_cancellation", True, "tester")
    assert not autonomy.can_send_alone("refund_cancellation", "low", False, [])


def test_double_review_and_double_send_are_blocked():
    d = run(service.process_email("IN-001"))
    service.review(d["id"], "approve", None, None, "t")
    with pytest.raises(ValueError):
        service.review(d["id"], "approve", None, None, "t")
    with connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbox WHERE email_id='IN-001'").fetchone()[0] == 1


def test_learning_creates_new_version_and_rollback_works():
    for eid in ("IN-001", "IN-002", "IN-003"):
        d = run(service.process_email(eid))
        short = d["reply"].split("\n\n")[0] + "\n\nShort answer here.\n\n" + config.SIGNATURE
        service.review(d["id"], "edit", short, "keep it shorter", "t")
    proposal = run(learning.propose_version())
    assert proposal["version"] == "draft_v2" and proposal["rules"]
    learning.activate("draft_v2")
    assert learning.active_version() == "draft_v2" and learning.style_rules("draft_v2")
    learning.activate(proposal["parent"])
    assert learning.active_version() == "draft_v1"


def test_rule_floor_overrides_a_model_that_calls_a_risky_email_safe():
    # IN-046 in the eval: a project follow-up the model treated as a safe how-to question.
    safe_looking = agent.Classification(category="how_to", risk="low", urgency="normal", summary="landing pages",
                                        product_question="", suspicious_instructions=False)
    _, reasons = agent.guard("Hi Oscar, here is how to edit landing pages.", safe_looking, None, None,
                             "Re: landing pages", "Following up on my email from last week. Any update?")
    assert "rules see follow up" in reasons
    _, reasons = agent.guard("Hi Hugo, sorry about the photos.", safe_looking, None, None,
                             "Lost our data", "If they are gone we will take legal action.")
    assert "rules see complaint" in reasons and "rules see high risk" in reasons
    _, reasons = agent.guard("Hi, go to Settings.", safe_looking, None, None, "Logo size", "How do I change my logo size?")
    assert reasons == []


def test_project_request_ending_in_a_question_mark_is_recognised():
    # IN-028: "Ideas?" at the end of an email; a trailing \b after "?" used to stop the rule from matching.
    cls = agent.classify_offline("Make search better", "Our search isn't great. We want filters and maybe some AI. Ideas?")
    assert cls.category == "project_request"
