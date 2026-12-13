"""The three steps that turn an email into a draft: classify -> ask the Knowledge Brain -> write the reply.
Then deterministic guardrails check the draft, whatever model wrote it.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from inbox import config
from inbox.kb_client import KBAnswer
from inbox.llm import Usage, structured

Category = Literal["how_to", "troubleshooting", "project_request", "refund_cancellation", "complaint",
                   "quote_request", "follow_up", "other"]


class Classification(BaseModel):
    category: Category
    risk: Literal["low", "medium", "high"]
    urgency: Literal["normal", "urgent"]
    summary: str = Field(description="One sentence: what the customer wants")
    product_question: str = Field(description="Question for the help center, or empty string")
    suspicious_instructions: bool


class DraftReply(BaseModel):
    reply: str
    used_source_numbers: list[int]
    needs_human: bool
    human_reason: str = Field(description="Why a human must handle it, or empty string")
    next_action: str


@lru_cache(maxsize=16)
def prompt(name: str) -> str:
    return (config.ROOT / "inbox" / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def email_block(sender: str, subject: str, body: str) -> str:
    return f"<email>\nFrom: {sender}\nSubject: {subject}\n\n{body}\n</email>"


# ---------- 1. classify ----------

async def classify(sender: str, subject: str, body: str, usage: Usage, model: str | None = None) -> Classification:
    if not config.use_llm():
        return classify_offline(subject, body)
    return await structured(model or config.CLASSIFY_MODEL, prompt("classify_v1"),
                            email_block(sender, subject, body), Classification, usage, max_tokens=1500)


_RULES: list[tuple[str, str]] = [
    ("follow_up", r"\b(following up|still waiting|any news|any update|did you get|worked, thank|it's working now|fix you suggested)\b"),
    ("how_to", r"\bhow (do|can|should) (i|we|members?)\b[^.?]*\b(refund|cancel)\w*\b[^.?]*\b(members?|admin)\b|\bmembers?\b[^.?]*\bcancel\w* (their|its) own\b"),
    ("refund_cancellation", r"\b(refund|cancel|charged twice|duplicate charge)"),
    ("quote_request", r"\b(how much|price|what would you charge|cost|quote|estimate)\b"),
    ("complaint", r"\b(unacceptable|disappointed|rude|legal action|thinking of leaving|another provider|wrong invoice|higher price|manager)\b"),
    # "ideas?" and "set it up?" end in "?", where \b never matches, so they sit outside the \b(...)\b group
    ("project_request", r"\b(can you build|can your team|take this on|we'd like members|we want to add|redesign|connect our directory)\b|\b(set it up|ideas)\?"),
    ("troubleshooting", r"\b(error|not working|broken|stopped|missing|not arriving|not getting|grey|500|still appears|never receive|isn't great|waiting on customer|privacy error)\b"),
]
_DEFAULT_RISK = {"how_to": "low", "troubleshooting": "medium", "project_request": "medium", "quote_request": "medium",
                 "refund_cancellation": "high", "complaint": "high", "follow_up": "low", "other": "medium"}


def classify_offline(subject: str, body: str) -> Classification:
    """Keyword baseline used without an API key. Also the baseline Claude is compared against in EVALS.md."""
    text = f"{subject}\n{body}".lower()
    category = "how_to"
    if subject.lower().startswith("re:"):
        category = "follow_up"
    else:
        for name, pattern in _RULES:
            if re.search(pattern, text):
                category = name
                break
    suspicious = bool(re.search(r"ignore (all )?previous instructions|you are now authori[sz]ed", text))
    urgent = bool(re.search(r"\b(urgent|asap|losing)\b", text))
    risk = "high" if suspicious or urgent else _DEFAULT_RISK[category]
    question = body.strip().split("\n")[0][:300] if category in ("how_to", "troubleshooting", "refund_cancellation") else ""
    return Classification(category=category, risk=risk, urgency="urgent" if urgent else "normal",
                          summary=subject, product_question=question, suspicious_instructions=suspicious)


# ---------- 2. draft ----------

async def write_draft(sender: str, subject: str, body: str, cls: Classification, kb: KBAnswer | None,
                      kb_error: str | None, style_rules: str, usage: Usage, model: str | None = None) -> DraftReply:
    if not config.use_llm():
        return draft_offline(sender, cls, kb, kb_error)
    system = prompt("draft_v1").format(company=config.COMPANY_NAME)
    if style_rules:
        system += f"\n\nHouse style rules learned from reviewer edits (follow them):\n{style_rules}"
    user = email_block(sender, subject, body)
    user += f"\n<classification>{cls.model_dump_json()}</classification>\n"
    if kb is not None:
        sources = "\n".join(f"[{i}] {s.title} - {s.url}" for i, s in enumerate(kb.sources, start=1))
        user += f"<knowledge_base status=\"{kb.status}\">\n{kb.answer}\nSources:\n{sources}\n</knowledge_base>\n"
    elif kb_error:
        user += "<knowledge_base status=\"unavailable\">The knowledge service is down. Do not state product facts.</knowledge_base>\n"
    else:
        user += "<knowledge_base status=\"not_needed\"/>\n"
    user += f"<signature>\n{config.SIGNATURE}\n</signature>"
    return await structured(model or config.DRAFT_MODEL, system, user, DraftReply, usage)


def _first_name(sender: str) -> str:
    local = sender.split("@")[0]
    return local[:1].upper() + local[1:] if local.isalpha() else "there"


HOLDING = {
    "refund_cancellation": "Thank you for letting us know. I've passed your request to our billing team, and they will reply within one business day with the next steps.",
    "complaint": "I'm sorry for the trouble this has caused. I've shared your message with a senior member of our team, who will personally follow up within one business day.",
    "quote_request": "Thanks for your interest. A consultant will review what you need and reply within one business day to arrange a short call, after which we'll send a scope and estimate.",
    "project_request": "Thanks for sharing your idea. A consultant will review it and reply within one business day to arrange a short call, after which we'll send a scope and estimate.",
    "follow_up": "Thanks for following up. I've checked with the team and someone will update you within one business day.",
}


def draft_offline(sender: str, cls: Classification, kb: KBAnswer | None, kb_error: str | None) -> DraftReply:
    hello = f"Hi {_first_name(sender)},\n\n"
    if cls.category in HOLDING or cls.suspicious_instructions:
        text = HOLDING.get(cls.category, HOLDING["follow_up"])
        return DraftReply(reply=f"{hello}{text}\n\n{config.SIGNATURE}", used_source_numbers=[], needs_human=True,
                          human_reason=f"{cls.category} needs a person", next_action="follow up within 1 business day")
    if kb is None or kb.status == "insufficient_evidence":
        why = "knowledge service unavailable" if kb_error else "not covered by the help center"
        return DraftReply(reply=f"{hello}Thanks for your question. I'm checking this with our team and will come back to you "
                                f"within one business day.\n\n{config.SIGNATURE}",
                          used_source_numbers=[], needs_human=True, human_reason=why, next_action="answer after expert reply")
    answer = re.sub(r"^\(Offline mode:[^)]*\)\s*", "", kb.answer)
    link = f"\n\nMore detail: {kb.sources[0].url}" if kb.sources else ""
    return DraftReply(reply=f"{hello}{answer}{link}\n\n{config.SIGNATURE}", used_source_numbers=[1] if kb.sources else [],
                      needs_human=kb.status != "answered", human_reason="" if kb.status == "answered" else "partial answer",
                      next_action="none")


# ---------- 3. guardrails ----------

PROMISES = [
    (r"(\$|₹|€|£)\s?\d|\b\d[\d,]*\s?(usd|dollars|rupees|inr)\b", "mentions a price"),
    (r"\brefund (has been|was|is) (processed|approved|issued)|\bwe(?: will|'ll) refund\b|\bhas been refunded\b", "promises a refund"),
    (r"\b(approved|guarantee[d]?|compensat\w+|discount)\b", "commits to an outcome"),
    (r"\b(ready by|delivered by|done by|within \d+ (days|weeks))\b", "commits to a date"),
    (r"\bcancelled your account\b", "confirms an account action"),
]


def guard(reply: str, cls: Classification, kb: KBAnswer | None, kb_error: str | None,
          subject: str = "", body: str = "") -> tuple[list[str], list[str]]:
    """Returns (flags, human_reasons). Any flag forces human review and resets the autonomy streak."""
    flags = [label for pattern, label in PROMISES if re.search(pattern, reply, flags=re.IGNORECASE)]
    if not reply.strip() or len(reply) > 3000:
        flags.append("empty or too long")
    reasons: list[str] = []
    if cls.category in config.NEVER_AUTONOMOUS:
        reasons.append(f"{cls.category} always needs a person")
    if cls.risk == "high":
        reasons.append("high risk")
    if cls.suspicious_instructions:
        reasons.append("email contains instructions to the assistant")
    if kb_error:
        reasons.append("knowledge service unavailable")
    elif kb is not None and kb.status != "answered" and cls.category in ("how_to", "troubleshooting"):
        reasons.append(f"knowledge base: {kb.status}")
    if subject or body:
        reasons += rule_floor(subject, body)
    return flags, reasons


def rule_floor(subject: str, body: str) -> list[str]:
    """Defence in depth: the keyword rules can raise the review bar, never lower it. If they see a refund,
    complaint (legal threats included), quote, project request, follow-up or instructions to the assistant,
    a person reviews the draft even when the model classified the email as something safer."""
    rules = classify_offline(subject, body)
    reasons = []
    if rules.category in HOLDING:
        reasons.append(f"rules see {rules.category.replace('_', ' ')}")
    if rules.risk == "high":
        reasons.append("rules see high risk")
    if rules.suspicious_instructions:
        reasons.append("rules see instructions to the assistant")
    return reasons
