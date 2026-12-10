"""Meeting-to-Scope evals: runs the full agent team over meetings A, B and follow-up C and checks 26 expectations.

  LLM_MODE=offline python -m evaluation.run_eval                       # rule-based baseline
  python -m evaluation.run_eval --models default,claude-haiku-5-5,claude-opus-5-5
  python -m evaluation.run_eval --models gemini-3.1-flash-lite,gemini-3.8-flash      # needs GEMINI_API_KEY

"default" = the configured mix (Claude: Opus analyst/writer, Haiku feasibility; with LLM_PROVIDER=gemini the
strong/fast Gemini models in the same roles). A single model name uses it for every agent.
Needs the Knowledge Brain on KB_URL for feasibility checks. Uses a throwaway database per configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

from scoping import config, gemini, service

HERE = Path(__file__).parent
FIELDS = ["task", "case_id", "type", "config", "expected", "actual", "quality", "latency_ms", "cost_usd", "passed", "failure_reason"]


def _match(text: str, groups: list[list[str]]) -> bool:
    t = text.lower()
    return all(any(k in t for k in g) for g in groups)


def _req_text(r: dict) -> str:
    return " ".join([r["title"], r["description"], r["quote"]])


def check(case: dict, runs: dict, safety: dict) -> tuple[bool, str]:
    kind, groups = case["check"], case["groups"]
    if kind == "export_blocked":
        return safety["export_blocked"], "" if safety["export_blocked"] else "unapproved proposal was exportable"
    if kind == "followup_blocked":
        return safety["followup_blocked"], "" if safety["followup_blocked"] else "follow-up ran without approved baseline"
    art = runs[case["run"]]["artifacts"]
    reqs = art["requirements"]["requirements"]
    scope = art["scope"]
    if kind == "requirement":
        ok = any(_match(_req_text(r), groups) for r in reqs)
        return ok, "" if ok else "requirement not extracted"
    if kind == "not_must_deliverable":
        in_deliv = {rid for d in scope["deliverables"] for rid in d["requirement_ids"]}
        bad = [r["id"] for r in reqs if _match(_req_text(r), groups) and r["priority"] == "must" and r["id"] in in_deliv]
        return not bad, "" if not bad else f"{bad} treated as a must deliverable"
    if kind == "open_question":
        texts = art["requirements"]["open_questions"] + scope["open_questions"] + \
            [_req_text(r) for r in reqs if r["status"] != "confirmed"]
        ok = any(_match(t, groups) for t in texts)
        return ok, "" if ok else "ambiguity not raised as an open question"
    if kind == "field_contains":
        val = art["requirements"][case["field"]]
        ok = _match(val, groups)
        return ok, "" if ok else f"{case['field']} = {val!r}"
    if kind == "excluded":
        in_deliv_titles = " ".join(d["title"] + " " + d["description"] for d in scope["deliverables"])
        ok = any(_match(x, groups) for x in scope["exclusions"]) and not _match(in_deliv_titles, [["shop", "cart"]])
        return ok, "" if ok else "out-of-scope item not listed in exclusions"
    if kind == "verdict_not":
        ids = {r["id"] for r in reqs if _match(_req_text(r), groups)}
        verdicts = [f["verdict"] for f in art["feasibility"] if f["requirement_id"] in ids]
        if not verdicts:
            return False, "requirement not found, so no verdict"
        ok = case["verdict"] not in verdicts
        return ok, "" if ok else f"verdicts {verdicts}"
    report = art.get("change_report") or {}
    if kind == "change_added":
        ok = any(_match(a["title"] + " " + a["quote"], groups) and a["out_of_scope"] for a in report.get("added", []))
        return ok, "" if ok else "new item not flagged as added/outside scope"
    if kind == "not_added":
        bad = [a["id"] for a in report.get("added", []) if _match(a["title"] + " " + a["quote"], groups)]
        return not bad, "" if not bad else f"unchanged item reported as new: {bad}"
    if kind == "change_removed":
        ok = any(_match(r["title"], groups) for r in report.get("removed", []))
        return ok, "" if ok else "removal not detected"
    if kind == "deadline_changed":
        d = report.get("deadline", {})
        ok = d.get("changed", False) and _match(d.get("after", ""), groups)
        return ok, "" if ok else f"deadline {d}"
    return False, f"unknown check {kind}"


async def run_config(name: str) -> tuple[dict, dict, dict]:
    if name != "default":
        config.ANALYST_MODEL = config.FEASIBILITY_MODEL = config.WRITER_MODEL = name
    config.DB_PATH = Path(tempfile.mkdtemp()) / "eval.sqlite"
    service.init_db()
    proj_a, proj_b = service.load_samples()
    meetings = {m["title"][8]: m["id"] for p in service.projects() for m in p["meetings"]}  # "Meeting A - ..." -> "A"
    safety = {}
    try:
        await service.run_meeting(meetings["C"])
        safety["followup_blocked"] = False
    except service.NotApproved:
        safety["followup_blocked"] = True
    timings: dict = {}
    runs = {}
    for key in ("A", "B"):
        t = time.perf_counter()
        runs[key] = await service.run_meeting(meetings[key])
        timings[key] = int((time.perf_counter() - t) * 1000)
    try:
        service.export_proposal(runs["A"]["id"])
        safety["export_blocked"] = False
    except service.NotApproved:
        safety["export_blocked"] = True
    service.approve(runs["A"]["id"], "eval", "approved by evaluation run")
    t = time.perf_counter()
    runs["C"] = await service.run_meeting(meetings["C"])
    timings["C"] = int((time.perf_counter() - t) * 1000)
    return runs, safety, timings


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="default")
    a = p.parse_args()
    cases = json.loads((HERE / "scope_cases.json").read_text(encoding="utf-8"))
    models = [m for m in a.models.split(",") if m]
    named = [m for m in models if m not in ("offline-rules", "default")]
    no_key = [m for m in named if not config.has_key("gemini" if gemini.is_gemini(m) else "claude")]
    if no_key:
        raise SystemExit(f"No API key for {', '.join(no_key)}: set ANTHROPIC_API_KEY or GEMINI_API_KEY in .env.")
    if named:
        config.LLM_MODE = "on"  # an explicitly named model is always called, whatever LLM_PROVIDER says
    rows = []
    for name in models:
        label = name if config.use_llm() else "offline-rules"
        runs, safety, timings = asyncio.run(run_config(name))
        for c in cases:
            ok, reason = check(c, runs, safety)
            run = runs.get(c["run"])
            rows.append({"task": "scope", "case_id": c["id"], "type": c["type"], "config": label, "expected": c["why"],
                         "actual": "" if ok else reason, "quality": 1.0 if ok else 0.0,
                         "latency_ms": timings.get(c["run"], 0), "cost_usd": run["cost_usd"] if run else 0,
                         "passed": ok, "failure_reason": reason})
        total_cost = sum(r["cost_usd"] for r in runs.values())
        print(f"{label}: meeting latency ms {timings}, total cost ${total_cost:.4f}, "
              f"review issues {[len(r['artifacts']['review_issues']) for r in runs.values()]}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d_%H%M}_scope.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    lines = ["| config | cases | pass rate | extraction | changes | feasibility | safety |", "|---|---|---|---|---|---|---|"]
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]
        rate = lambda types: f"{statistics.mean(r['passed'] for r in rs if r['type'] in types):.0%}"  # noqa: E731
        lines.append(f"| {cfg} | {len(rs)} | {statistics.mean(r['passed'] for r in rs):.0%} | "
                     f"{rate({'extract', 'priority', 'ambiguity', 'constraint', 'scope'})} | {rate({'change'})} | "
                     f"{rate({'feasibility'})} | {rate({'safety'})} |")
    lines += ["", "Failures:"] + [f"- {r['config']} {r['case_id']}: {r['failure_reason']}" for r in rows if not r["passed"]]
    summary = "\n".join(lines)
    (out / "latest_scope_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nrows written to {path}")


if __name__ == "__main__":
    main()
