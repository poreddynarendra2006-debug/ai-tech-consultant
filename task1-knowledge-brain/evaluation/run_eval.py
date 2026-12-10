"""Knowledge Brain evals.

  python -m evaluation.run_eval                      # retrieval: vector vs keyword vs hybrid (free, no API key)
  python -m evaluation.run_eval --answers --models claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5
  python -m evaluation.run_eval --answers --models gemini-3.1-flash-lite,gemini-3.8-flash   # needs GEMINI_API_KEY

Writes evaluation/results/<time>_kb.csv (one row per case and configuration) and prints a summary table.
Failed cases are kept, never removed.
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

from kb import config as kbconfig
from kb import gemini
from kb.answer import OFFLINE_MODEL, answer_question
from kb.config import settings, use_llm
from kb.db import init_db
from kb.retrieval.search import search, warmup
from kb.schemas import QueryRequest

HERE = Path(__file__).parent
FIELDS = ["task", "case_id", "type", "config", "expected", "actual", "quality", "latency_ms", "cost_usd", "passed", "failure_reason"]


EXPERT_ID_START = 9_000_000_000  # expert answers are stored with ids from here (kb/escalations.py)


def load_cases() -> list[dict]:
    """Fixed cases plus every question a human expert answered (escalated_questions.jsonl): once an expert has
    answered, the system must find that answer from then on."""
    cases = json.loads((HERE / "kb_cases.json").read_text(encoding="utf-8"))
    extra = HERE / "escalated_questions.jsonl"
    if extra.exists():
        for n, line in enumerate(extra.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                cases.append({"id": f"EXP-{n:03d}", "type": "expert", "question": json.loads(line)["question"],
                              "expected_ids": [], "expert": True, "must_contain": []})
    return cases


def _expected(c: dict, ids) -> bool:
    return any(a >= EXPERT_ID_START for a in ids) if c.get("expert") else bool(set(ids) & set(c["expected_ids"]))


def eval_retrieval(cases: list[dict], k: int = 6) -> list[dict]:
    rows = []
    for mode in ("vector", "keyword", "hybrid"):
        for c in cases:
            t = time.perf_counter()
            hits = search(c["question"], k, mode)
            ms = int((time.perf_counter() - t) * 1000)
            ids = [h.article_id for h in hits]
            if c["expected_ids"] or c.get("expert"):
                rank = next((i + 1 for i, a in enumerate(ids) if _expected(c, [a])), None)
                passed = rank is not None
                quality = round(1 / rank, 3) if rank else 0.0  # reciprocal rank
                reason = "" if passed else f"expected {c['expected_ids'] or 'expert answer'} not in top {k}"
            else:
                best = hits[0].similarity if hits else 0.0
                passed = best < settings.min_relevance  # the gate must stop the question before the model
                quality = 1.0 if passed else 0.0
                reason = "" if passed else f"best similarity {best} >= gate {settings.min_relevance}"
            rows.append({"task": "knowledge", "case_id": c["id"], "type": c["type"], "config": f"retrieval-{mode}",
                         "expected": c["expected_ids"], "actual": ids[:3], "quality": quality, "latency_ms": ms,
                         "cost_usd": 0, "passed": passed, "failure_reason": reason})
    return rows


async def eval_answers(cases: list[dict], models: list[str]) -> list[dict]:
    rows = []
    for model in models:
        for c in cases:
            req = QueryRequest(question=c["question"], model=model if model != OFFLINE_MODEL else None, escalate=False)
            try:
                r = await answer_question(req)
            except Exception as e:  # keep failures as rows
                rows.append({"task": "knowledge", "case_id": c["id"], "type": c["type"], "config": model, "expected": "",
                             "actual": "", "quality": 0, "latency_ms": 0, "cost_usd": 0, "passed": False,
                             "failure_reason": f"error: {e}"})
                continue
            cited = {s.article_id for s in r.sources}
            problems = []
            if c["expected_ids"] or c.get("expert"):
                if r.status == "insufficient_evidence":
                    problems.append("abstained on an answerable question")
                if not _expected(c, cited):
                    problems.append("no correct citation")
                missing = [w for w in c["must_contain"] if w.lower() not in r.answer.lower()]
                if missing:
                    problems.append(f"missing {missing}")
                checks = 3
            else:
                if r.status != "insufficient_evidence":
                    problems.append(f"answered an unanswerable question ({r.status})")
                checks = 1
            rows.append({"task": "knowledge", "case_id": c["id"], "type": c["type"], "config": r.usage.model or model,
                         "expected": c["expected_ids"], "actual": f"{r.status}: {sorted(cited)}",
                         "quality": round(1 - len(problems) / checks, 3), "latency_ms": r.latency_ms,
                         "cost_usd": r.usage.cost_usd, "passed": not problems, "failure_reason": "; ".join(problems)})
    return rows


def summarise(rows: list[dict]) -> str:
    out = ["| config | cases | pass rate | mean quality | median latency ms | p90 latency ms | cost per case USD |",
           "|---|---|---|---|---|---|---|"]
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        lat = sorted(r["latency_ms"] for r in rs)
        out.append(f"| {cfg} | {len(rs)} | {sum(r['passed'] for r in rs) / len(rs):.0%} | "
                   f"{statistics.mean(r['quality'] for r in rs):.2f} | {statistics.median(lat):.0f} | "
                   f"{lat[min(len(lat) - 1, int(0.9 * len(lat)))]:.0f} | {statistics.mean(r['cost_usd'] for r in rs):.5f} |")
    failures = [f"- {r['config']} {r['case_id']}: {r['failure_reason']}" for r in rows if not r["passed"]]
    return "\n".join(out + ["", "Failures:"] + (failures or ["- none"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also evaluate full answers (calls the model if a key is set)")
    parser.add_argument("--models", default="", help="comma-separated answer models")
    args = parser.parse_args()
    init_db()
    warmup()
    cases = load_cases()
    rows = eval_retrieval(cases)
    if args.answers:
        models = [m for m in args.models.split(",") if m] or [settings.answer_model if use_llm() else OFFLINE_MODEL]
        named = [m for m in models if m not in (OFFLINE_MODEL, "default")]
        no_key = [m for m in named if not kbconfig.has_key("gemini" if gemini.is_gemini(m) else "claude")]
        if no_key:
            raise SystemExit(f"No API key for {', '.join(no_key)}: set ANTHROPIC_API_KEY or GEMINI_API_KEY in .env.")
        if named:
            kbconfig.LLM_MODE = "on"  # an explicitly named model is always called, whatever LLM_PROVIDER says
        rows += asyncio.run(eval_answers(cases, models))
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d_%H%M}_kb.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    (out_dir / "latest_kb_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nrows written to {path}")


if __name__ == "__main__":
    main()
