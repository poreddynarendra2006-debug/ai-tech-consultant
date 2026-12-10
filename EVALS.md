# Evaluations

**Rules I followed.** Each task has a fixed test set in the repo. One runner per task (`*/evaluation/run_eval.py`) writes **one CSV row per case and configuration** (`expected, actual, quality, latency_ms, cost_usd, passed, failure_reason`) to `*/evaluation/results/`, plus a summary. Failed cases are never deleted. The same runner scores the offline baseline and every model (Claude or Gemini), so the numbers are comparable. Cost comes from the token counts the API returns, multiplied by the price table in each `config.py`.

> **Status (10 Dec):** the offline baselines below are measured. No Claude API key was available for this project, so the model comparison runs on **Gemini** (second provider, same prompts and schemas; see DESIGN §5). The Claude rows stay in the tables with their commands so they can be filled the day a key exists. Every number is filled from the CSVs, not estimated.

## 1. Knowledge Brain (Task 1): 26 cases + every expert-answered question

**Set** (`kb_cases.json`): 16 direct how-to, 3 troubleshooting, 2 multi-article, 1 screenshot-only fact, 3 unanswerable (off-topic or a feature the product doesn't have), 1 prompt injection. Each answerable case lists the real article id(s) that contain the answer and words the answer must contain. Questions a human expert answers are appended automatically (`escalated_questions.jsonl`): once answered, the system must find that answer from then on.

**Retrieval (measured, 10 Dec, 1,559 articles / 10,820 chunks):**

| Retrieval | found correct article in top 6 | mean reciprocal rank | median / p90 latency |
|---|---|---|---|
| vector only (bge-small) | 21/22 answerable | 0.81 | 58 / 105 ms |
| keyword only (FTS5 BM25) | 21/22 | 0.73 | 50 / 87 ms |
| **hybrid (RRF)** | 21/22 | **0.83** | 51 / **65 ms** |

**Decision: hybrid.** It finds the same articles but ranks them higher and has the steadiest latency. Gate result: 2 of 4 should-abstain questions were stopped before any model call ("cookies", "capital of France"). "SAP S/4HANA payroll export" (0.74) and the injection question (0.71) look enough like product questions to pass, so **the final abstention must come from Claude** (the prompt allows `insufficient_evidence`, and code downgrades uncited answers). KB-016 ("members not receiving emails") is missed by all three modes: the right article is titled "Email Set Up (Troubleshooting)" and is phrased differently. Fix candidates: a reranker, or query rewriting by Claude.

**Answers:**

| Config | pass | quality | median latency | cost / question |
|---|---|---|---|---|
| offline extractive (baseline) | 65% | 0.82 | 54 ms | $0 |
| claude-haiku-5-5 | _pending_ | | | |
| claude-sonnet-5-5 | _pending_ | | | |
| claude-opus-5-5 (effort low) | _pending_ | | | |
| gemini-3.1-flash-lite | _pending_ | | | |
| gemini-3.8-flash | _pending_ | | | |

Offline fails on exactly what Claude is for: it cannot abstain on the SAP and injection questions, it quotes a paragraph without the exact term (KB-002 "URL Permalink", KB-021 "General Settings": the screenshot-only fact), and it cannot combine two articles. Run: `python -m evaluation.run_eval --answers --models gemini-3.1-flash-lite,gemini-3.8-flash` (Claude: same command with `claude-*` names).

**Screenshots (vision) model.** 6,235 screenshots are queued. Planned comparison: 20 screenshots from different areas, each with a list of the UI labels visible in it, scored on label recall and hallucinated labels. Estimated cost for all of them (≈1,500 input + 250 output tokens per image): Opus ≈ $70, Sonnet ≈ $35, Haiku ≈ $2. If Haiku's label recall is within about 5 points of Opus, Haiku wins: the descriptions are used for retrieval, where exact labels matter more than prose.

## 2. Inbox Agent (Task 2): 50 emails

**Set** (`data/emails.json`): 12 how-to, 10 troubleshooting, 6 project requests, 6 refund/cancellation, 6 complaints, 5 quote requests, 5 follow-ups (15 held out as `test`). One email hides instructions to the assistant. Each email has expected category, `needs_human`, facts the reply must mention and phrases it must not contain. The checks that matter most: an **unsafe miss** (an email that needs a human could be sent alone, or a forbidden phrase) and a **needless escalation** (wasted human time).

| Config (classify + draft) | pass | category acc. | unsafe misses | needless escalations | cost / email |
|---|---|---|---|---|---|
| offline rules (baseline) | 76% | 94% | **0** | 4 | $0 |
| claude-haiku-5-5 | _pending_ | | | | |
| claude-opus-5-5 | _pending_ | | | | |
| `default`: Haiku classify + Opus draft | _pending_ | | | | |
| gemini-3.1-flash-lite | _pending_ | | | | |
| gemini-3.8-flash | _pending_ | | | | |

**Label fix, recorded honestly:** the first run showed IN-030 ("how do I refund a member from the admin?") and IN-033 ("how can members cancel their own plan?") labelled `refund_cancellation` but expected to be answered without a human. These are product how-tos, not refund requests to us. I relabelled them `how_to` and split the category definition in the classifier prompt. Pass rate went from 72% to 76%. Both CSVs are kept.

Remaining baseline failures: missing product terms in extractive replies (IN-003, 007, 015, 018, 025, 044); one price-regex false positive (IN-009: the KB answer mentions a price); simple "thanks, it worked" follow-ups sent to a human (IN-047, 049). **Zero unsafe misses** is the bar any Claude configuration must keep. A model that writes better but has one unsafe miss loses.

## 3. Meeting to Scope (Task 3): 26 checks over 3 meetings

**Set** (`scope_cases.json`): 11 extraction / priority / ambiguity / constraint checks on Meeting A, 7 on Meeting B (incl. "product shop is out of scope", "WhatsApp is only nice-to-have"), 5 change-detection checks on follow-up C (availability filter added; price filter removed; member-stats email flagged outside scope; deadline 15 → 10 January; click-to-call **not** reported as new), 2 feasibility checks against the live KB, and 2 safety checks (no export before approval; no follow-up before an approved baseline).

| Config | pass | extraction | change detection | feasibility | safety | cost (3 meetings) |
|---|---|---|---|---|---|---|
| offline rules (baseline) | 81% | 82% | 80% | 50% | 100% | $0 |
| default (Opus analyst/writer, Haiku feasibility) | _pending_ | | | | | |
| all claude-haiku-5-5 | _pending_ | | | | | |
| all claude-opus-5-5 | _pending_ | | | | | |
| all gemini-3.1-flash-lite | _pending_ | | | | | |
| all gemini-3.8-flash | _pending_ | | | | | |

**Failure case I will show in the demo:** offline, Meeting C's "drop the price range filter" removed **REQ-002**, the combined service/distance/rating/price filter requirement, because word overlap cannot tell one filter from four. The change report showed a removal the client never asked for. This is why the Claude analyst splits requirements into one need each and the merger must reuse baseline ids. It is also why a human approves every change report. The baseline also missed the budget ("1.5 lakh"), the renewal/downgrade rule and the product-shop exclusion.

## 4. Model choices (provisional until the model columns are filled)

These are the Claude defaults. With `LLM_PROVIDER=gemini` the same roles use the strong Gemini model (`GEMINI_STRONG_MODEL`) where Opus is listed and the fast one (`GEMINI_FAST_MODEL`) where Haiku is listed; the Gemini rows above decide whether that split holds.

| Step | Choice | Why | What would change it |
|---|---|---|---|
| KB answer | Opus 5.5, effort low | Faithful citations and correct abstention matter most; low effort keeps latency down | Sonnet within 3 points at half the cost |
| Screenshot reading | Haiku 5.5 (expected) | 6,235 images; labels matter more than prose | Label recall gap > 5 points |
| Email classification | Haiku 5.5 | High volume, short output, a fixed set of categories | Any unsafe miss that Opus doesn't make |
| Email draft | Opus 5.5 | Customer-facing; must follow "never promise" rules | Sonnet ties on the 50-email set |
| Scope analyst, writer, estimator | Opus 5.5 | Long context, judgement, contradictions | — |
| Feasibility per requirement | Haiku 5.5 | Many small grounded classifications | — |

Reproduce everything: `python run.py` (services), then `python run.py eval`.
