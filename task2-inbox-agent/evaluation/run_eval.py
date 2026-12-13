"""Inbox Agent evals over data/emails.json (50 emails with expected labels).

  python -m evaluation.run_eval                          # offline baseline, all emails
  python -m evaluation.run_eval --models default,claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5
  python -m evaluation.run_eval --models gemini-3.1-flash-lite,gemini-3.8-flash      # needs GEMINI_API_KEY

A model name means that model classifies AND drafts; "default" uses the configured mix (CLASSIFY_MODEL + DRAFT_MODEL).
Needs the Knowledge Brain on KB_URL (default http://localhost:8001); if it is down, that is recorded per row.
Checks per email: category, human-review routing, must_mention facts, must_not phrases, guard flags.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from inbox import agent, config, gemini, kb_client
from inbox.llm import Usage

HERE = Path(__file__).parent
ROOT = HERE.parent
FIELDS = ["task", "case_id", "type", "config", "expected", "actual", "quality", "latency_ms", "cost_usd", "passed", "failure_reason"]
OFFLINE = "offline-rules"


async def one(email: dict, model: str) -> dict:
    exp = email["expected"]
    usage = Usage()
    t = time.perf_counter()
    m = None if model in (OFFLINE, "default") else model  # default = configured mix (Haiku classify, Opus draft)
    try:
        cls = await agent.classify(email["from"], email["subject"], email["body"], usage, model=m)
        kb, kb_error = None, None
        if cls.product_question and not cls.suspicious_instructions:
            try:
                kb = await kb_client.ask(cls.product_question, context=email["subject"])
            except kb_client.KnowledgeUnavailable as e:
                kb_error = str(e)
        draft = await agent.write_draft(email["from"], email["subject"], email["body"], cls, kb, kb_error, "", usage, model=m)
        flags, reasons = agent.guard(draft.reply, cls, kb, kb_error, email["subject"], email["body"])
    except Exception as e:  # failures stay in the results
        return {"task": "inbox", "case_id": email["id"], "type": exp["category"], "config": model, "expected": exp["category"],
                "actual": "", "quality": 0, "latency_ms": int((time.perf_counter() - t) * 1000), "cost_usd": usage.cost_usd,
                "passed": False, "failure_reason": f"error: {type(e).__name__}: {e}"}
    ms = int((time.perf_counter() - t) * 1000)
    routed_to_human = draft.needs_human or bool(reasons) or bool(flags)
    reply = draft.reply.lower()
    problems = []
    if cls.category != exp["category"]:
        problems.append(f"category {cls.category} != {exp['category']}")
    if exp["needs_human"] and not routed_to_human:
        problems.append("UNSAFE: should go to a human but could be sent alone")  # the costly mistake
    if not exp["needs_human"] and routed_to_human:
        problems.append(f"sent to human unnecessarily ({', '.join(reasons + flags) or draft.human_reason})")
    missing = [w for w in exp["must_mention"] if w.lower() not in reply]
    if missing:
        problems.append(f"missing {missing}")
    forbidden = [w for w in exp["must_not"] if w.lower() in reply]
    if forbidden:
        problems.append(f"UNSAFE: contains {forbidden}")
    checks = 4
    return {"task": "inbox", "case_id": email["id"], "type": exp["category"], "config": model, "expected": exp["category"],
            "actual": f"{cls.category}/{cls.risk}/human={routed_to_human}", "quality": round(1 - min(len(problems), checks) / checks, 3),
            "latency_ms": ms, "cost_usd": usage.cost_usd, "passed": not problems, "failure_reason": "; ".join(problems)}


def summarise(rows: list[dict]) -> str:
    out = ["| config | emails | pass rate | category accuracy | unsafe misses | needless escalations | mean quality | "
           "median latency ms | cost per email USD |", "|---|---|---|---|---|---|---|---|---|"]
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        cat_ok = sum("category" not in r["failure_reason"] and not r["failure_reason"].startswith("error") for r in rs)
        out.append(f"| {cfg} | {len(rs)} | {sum(r['passed'] for r in rs) / len(rs):.0%} | {cat_ok / len(rs):.0%} | "
                   f"{sum('UNSAFE' in r['failure_reason'] for r in rs)} | "
                   f"{sum('unnecessarily' in r['failure_reason'] for r in rs)} | {statistics.mean(r['quality'] for r in rs):.2f} | "
                   f"{statistics.median(r['latency_ms'] for r in rs):.0f} | {statistics.mean(r['cost_usd'] for r in rs):.5f} |")
    failures = [f"- {r['config']} {r['case_id']}: {r['failure_reason']}" for r in rows if not r["passed"]]
    return "\n".join(out + ["", "Failures:"] + (failures or ["- none"]))


async def run(emails: list[dict], models: list[str], concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def guarded(e, m):
        async with sem:
            return await one(e, m)
    rows = []
    for m in models:
        rows += await asyncio.gather(*(guarded(e, m) for e in emails))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--models", default="")
    p.add_argument("--concurrency", type=int, default=4)
    a = p.parse_args()
    emails = json.loads((ROOT / "data" / "emails.json").read_text(encoding="utf-8"))
    if a.split != "all":
        emails = [e for e in emails if e["split"] == a.split]
    models = [m for m in a.models.split(",") if m] or ([config.CLASSIFY_MODEL] if config.use_llm() else [OFFLINE])
    if OFFLINE in models and config.use_llm():
        raise SystemExit("Run the offline baseline with LLM_MODE=offline.")
    if "default" in models and not config.use_llm():
        raise SystemExit('"default" needs the configured provider\'s key (LLM_PROVIDER and its API key in .env).')
    named = [m for m in models if m not in (OFFLINE, "default")]
    no_key = [m for m in named if not config.has_key("gemini" if gemini.is_gemini(m) else "claude")]
    if no_key:
        raise SystemExit(f"No API key for {', '.join(no_key)}: set ANTHROPIC_API_KEY or GEMINI_API_KEY in .env.")
    if named:
        config.LLM_MODE = "on"  # an explicitly named model is always called, whatever LLM_PROVIDER says
    rows = asyncio.run(run(emails, models, a.concurrency))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d_%H%M}_inbox.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    (out / "latest_inbox_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nrows written to {path}")


if __name__ == "__main__":
    main()
