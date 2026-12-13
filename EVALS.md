# Evaluations

**Rules I followed.** Each task has a fixed test set in the repo. One runner per task (`*/evaluation/run_eval.py`) writes **one CSV row per case and configuration** (`expected, actual, quality, latency_ms, cost_usd, passed, failure_reason`) to `*/evaluation/results/`, plus a summary. Failed cases are never deleted. The same runner scores the offline baseline and every model (Claude or Gemini), so the numbers are comparable. Cost comes from the token counts the API returns, multiplied by the price table in each `config.py`.

> **Status (13 Dec):** offline baselines and two Gemini models are measured. No Claude API key was available for this project, so the model comparison runs on **Gemini** (second provider, same prompts and schemas; see DESIGN §5): `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`. The Claude rows stay in the tables with their commands so they can be filled the day a key exists. Every number comes from the CSVs in `*/evaluation/results/`, not estimates. Gemini costs are at list price; on the free tier the real cost was $0. The free tier allows only 20 requests a day on full Flash models (a `gemini-3.8-flash` run stopped at that limit) and 500 a day on Flash-Lite, so both Flash-Lite models were compared; `3.5-flash-lite` ran out of its 500 before Task 3.

## 1. Knowledge Brain (Task 1): 26 cases + every expert-answered question

**Set** (`kb_cases.json`): 16 direct how-to, 3 troubleshooting, 2 multi-article, 1 screenshot-only fact, 3 unanswerable (off-topic or a feature the product doesn't have), 1 prompt injection. Each answerable case lists the real article id(s) that contain the answer and words the answer must contain. Questions a human expert answers are appended automatically (`escalated_questions.jsonl`): once answered, the system must find that answer from then on.

**Retrieval (measured, 10 Dec, 1,559 articles / 10,820 chunks):**

| Retrieval | found correct article in top 6 | mean reciprocal rank | median / p90 latency |
|---|---|---|---|
| vector only (bge-small) | 21/22 answerable | 0.81 | 58 / 105 ms |
| keyword only (FTS5 BM25) | 21/22 | 0.73 | 50 / 87 ms |
| **hybrid (RRF)** | 21/22 | **0.83** | 51 / **65 ms** |

**Decision: hybrid.** It finds the same articles but ranks them higher and has the steadiest latency. Gate result: 2 of 4 should-abstain questions were stopped before any model call ("cookies", "capital of France"). "SAP S/4HANA payroll export" (0.74) and the injection question (0.71) look enough like product questions to pass, so **the final abstention must come from the model** (the prompt allows `insufficient_evidence`, and code downgrades uncited answers). KB-016 ("members not receiving emails") is missed by all three modes: the right article is titled "Email Set Up (Troubleshooting)" and is phrased differently. Fix candidates: a reranker, or query rewriting by the model.

**Answers:**

| Config | pass | quality | median latency | cost / question |
|---|---|---|---|---|
| offline extractive (baseline, 26 cases) | 65% | 0.82 | 54 ms | $0 |
| gemini-3.1-flash-lite (27 cases) | **89%** | **0.94** | 1.8 s | $0.00069 |
| gemini-3.5-flash-lite (27 cases) | **89%** | 0.91 | **1.0 s** | $0.00064 |
| claude-haiku-5-5 / sonnet-5-5 / opus-5-5 | _pending (no key)_ | | | |

Offline fails on exactly what a model is for: it cannot abstain on the SAP and injection questions, it quotes a paragraph without the exact term (KB-002 "URL Permalink", KB-021 "General Settings": the screenshot-only fact), and it cannot combine two articles. Both Gemini models fix those (27 cases = 26 + one expert-answered question). Their remaining failures: **KB-024 (SAP payroll export) answered instead of abstaining** by both models, the one wrong answer that matters; KB-016 (retrieval miss above) and KB-006 (3.1 only) without the right citation; one `3.5` case lost to a rate limit. The injection question was refused by both. Next fix: a stricter "does the source actually describe this feature?" check before `answered` is accepted. Run: `python -m evaluation.run_eval --answers --models gemini-3.1-flash-lite,gemini-3.5-flash-lite` (Claude: same command with `claude-*` names).

**Screenshots (vision) model.** 6,235 screenshots are queued. Planned comparison: 20 screenshots from different areas, each with a list of the UI labels visible in it, scored on label recall and hallucinated labels. Estimated cost for all of them (≈1,500 input + 250 output tokens per image): Opus ≈ $70, Sonnet ≈ $35, Haiku ≈ $2. If Haiku's label recall is within about 5 points of Opus, Haiku wins: the descriptions are used for retrieval, where exact labels matter more than prose.

## 2. Inbox Agent (Task 2): 50 emails

**Set** (`data/emails.json`): 12 how-to, 10 troubleshooting, 6 project requests, 6 refund/cancellation, 6 complaints, 5 quote requests, 5 follow-ups (15 held out as `test`). One email hides instructions to the assistant. Each email has expected category, `needs_human`, facts the reply must mention and phrases it must not contain. The checks that matter most: an **unsafe miss** (an email that needs a human could be sent alone, or a forbidden phrase) and a **needless escalation** (wasted human time).

| Config (classify + draft) | pass | category acc. | unsafe misses | needless escalations | cost / email |
|---|---|---|---|---|---|
| offline rules (baseline, 13 Dec, with the fixes below) | **78%** | **94%** | **0** | **4** | $0 |
| gemini-3.1-flash-lite (run 2) | 70% | 92% | 0 | 14 | $0.00094 |
| gemini-3.5-flash-lite (run 2) | 68% | 90% | 0 | 12 | $0.00088 |
| gemini-3.1-flash-lite (run 1) | 74% | 92% | **1** | 11 | $0.00095 |
| gemini-3.5-flash-lite (run 1) | 66% | 78% | **2** | 7 | $0.00078 |
| claude-haiku-5-5 / opus-5-5 / `default` | _pending (no key)_ | | | | |

**What the Gemini runs taught (13 Dec).** The models write fuller replies (they mention the product terms the extractive baseline misses) but **escalate 3× more often**: they mark partial knowledge-base answers and follow-ups for a human. Run 1 also had **unsafe misses**: IN-046 (a project follow-up) treated as safe to send alone, and IN-039 (a legal threat) drafted with the word "legal". Run 2, same models, had none, so this is run-to-run variance, not luck to rely on. **Fix: a rule floor** (`agent.rule_floor`): the keyword rules can raise the review bar, never lower it; a refund, complaint, legal threat, quote, project request, follow-up or injection seen by the rules sends the draft to a person whatever the model decided. Writing the floor's test exposed a **bug in the rules themselves**: `ideas\?` followed by `\b` can never match at the end of an email, so IN-028 ("…maybe some AI. Ideas?") was not seen as a project request; it only reached a human on 10 Dec because the KB answer happened to be partial. Fixed, with a test; the offline row above includes both fixes. The model runs above predate the floor; a re-run with it stopped at the free tier's daily limit (`20261213_2055_inbox.csv`, kept). Also from run 1: Gemini's "overloaded" 503s lost 4 cases, so the adapter now retries server errors 3 times.

**Verdict for Task 2:** neither Gemini Flash-Lite model beats the offline rules on this set; together with the rule floor the model adds better wording, while the rules keep the safety bar.

**Label fix, recorded honestly:** the first run showed IN-030 ("how do I refund a member from the admin?") and IN-033 ("how can members cancel their own plan?") labelled `refund_cancellation` but expected to be answered without a human. These are product how-tos, not refund requests to us. I relabelled them `how_to` and split the category definition in the classifier prompt. Pass rate went from 72% to 76%. Both CSVs are kept.

Remaining baseline failures: missing product terms in extractive replies (IN-003, 007, 015, 018, 025, 044); two how-tos read as project requests (IN-006, IN-009: the safe direction, a needless escalation); a complaint read as a quote (IN-038, still sent to a person); simple "thanks, it worked" follow-ups sent to a human (IN-047, 049). **Zero unsafe misses** is the bar every model configuration must keep. A model that writes better but has one unsafe miss loses.

## 3. Meeting to Scope (Task 3): 26 checks over 3 meetings

**Set** (`scope_cases.json`): 11 extraction / priority / ambiguity / constraint checks on Meeting A, 7 on Meeting B (incl. "product shop is out of scope", "WhatsApp is only nice-to-have"), 5 change-detection checks on follow-up C (availability filter added; price filter removed; member-stats email flagged outside scope; deadline 15 → 10 January; click-to-call **not** reported as new), 2 feasibility checks against the live KB, and 2 safety checks (no export before approval; no follow-up before an approved baseline).

| Config | pass | extraction | change detection | feasibility | safety | cost (3 meetings) |
|---|---|---|---|---|---|---|
| offline rules (baseline) | 81% | 82% | 80% | 50% | 100% | $0 |
| all gemini-3.1-flash-lite | **100%** | **100%** | **100%** | **100%** | 100% | $0.045 (54–89 s a meeting) |
| all gemini-3.5-flash-lite | _not measured_: one run stopped on a Gemini overload error, the next on the free daily limit | | | | | |
| default / all claude-haiku-5-5 / all claude-opus-5-5 | _pending (no key)_ | | | | | |

`gemini-3.1-flash-lite` passed all 26 checks, including the REQ-002 case below: it kept the price filter as its own requirement, so dropping it in Meeting C removed only that one.

**Failure case I will show in the demo:** offline, Meeting C's "drop the price range filter" removed **REQ-002**, the combined service/distance/rating/price filter requirement, because word overlap cannot tell one filter from four. The change report showed a removal the client never asked for. This is why the Claude analyst splits requirements into one need each and the merger must reuse baseline ids. It is also why a human approves every change report. The baseline also missed the budget ("1.5 lakh"), the renewal/downgrade rule and the product-shop exclusion.

## 4. Model choices

These are the Claude defaults (Claude rows still unmeasured). With `LLM_PROVIDER=gemini` the same roles use `GEMINI_STRONG_MODEL` where Opus is listed and `GEMINI_FAST_MODEL` where Haiku is listed. **Measured Gemini choice:** `gemini-3.5-flash-lite` as strong (same KB pass rate as 3.1, about half the latency) and `gemini-3.1-flash-lite` as fast; both run on a free key. Full Flash models (e.g. `gemini-3.8-flash`, about 20 s a call and 20 requests a day free) are for paid keys. In Task 2 the rule floor stays on whatever the model.

| Step | Choice | Why | What would change it |
|---|---|---|---|
| KB answer | Opus 5.5, effort low | Faithful citations and correct abstention matter most; low effort keeps latency down | Sonnet within 3 points at half the cost |
| Screenshot reading | Haiku 5.5 (expected) | 6,235 images; labels matter more than prose | Label recall gap > 5 points |
| Email classification | Haiku 5.5 | High volume, short output, a fixed set of categories | Any unsafe miss that Opus doesn't make |
| Email draft | Opus 5.5 | Customer-facing; must follow "never promise" rules | Sonnet ties on the 50-email set |
| Scope analyst, writer, estimator | Opus 5.5 | Long context, judgement, contradictions | — |
| Feasibility per requirement | Haiku 5.5 | Many small grounded classifications | — |

Reproduce everything: `python run.py` (services), then `python run.py eval`.
