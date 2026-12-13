# Design

## 1. The system in one picture

```
                    support.brilliantdirectories.com (sitemap.xml, 1,560 articles)
                                   │  polite, resumable crawl (daily: only changed lastmod)
                                   ▼
┌────────────────────────── Task 1: Knowledge Brain :8001 ──────────────────────────┐
│ parse article → screenshots described by Claude → chunks → local embeddings + FTS5│
│ hybrid search (vector + BM25, rank fusion) → relevance gate → Claude cited answer │
│ "insufficient evidence" → expert task → expert answer indexed as a new source     │
└──────────────▲──────────────────────────────────────────────▲─────────────────────┘
          POST /query                                     POST /query
               │                                               │
┌──────── Task 2: Inbox Agent :8002 ────────┐   ┌──── Task 3: Meeting to Scope :8003 ────┐
│ classify → ask KB → draft → guardrails →  │   │ analyst → feasibility (asks KB) →      │
│ human approve/edit/reject → learn style → │   │ scope → estimate → proposal → review → │
│ autonomy per category (20 unchanged)      │   │ human approval → change report vs base │
└───────────────────────────────────────────┘   └────────────────────────────────────────┘
```

Three separate services with three databases (SQLite). Task 2 and Task 3 use Task 1 **only through its HTTP API**, as an outside team would. If the Knowledge Brain is down, both keep working and say so: the inbox writes a holding reply and sends it to a human, and the scope builder marks feasibility "needs clarification".

**Why Python everywhere:** one language per task was required. Python has the best tools for crawling, embeddings and evals, and the official Anthropic SDK. Using one stack across all three means one setup command and shared habits (pydantic schemas, FastAPI, pytest).

**Why SQLite:** one file per service, no server to install, and FTS5 gives BM25 keyword search for free. About 11k chunks × 384 dimensions fit in memory as a numpy matrix (about 16 MB), so a vector database would add moving parts with no benefit at this size. If the corpus grew 100×, I would move to Postgres + pgvector.

## 2. Task 1: Knowledge Brain

**Crawl.** The sitemap gives each article URL and `lastmod`. `plan()` compares it with the database and returns new, changed and removed articles. The daily run therefore fetches only what changed. Politeness: two requests at a time with a 1 s delay held inside each slot, a named User-Agent, exponential backoff, and `Retry-After` honoured on 429/503. Every URL sits in a `crawl_queue` table, so a crash or Ctrl+C resumes where it stopped, and a run left "running" is marked interrupted at the next start. A 404/410 page is marked removed (`PageGone`) instead of failing the run; one real sitemap URL returns 404. A safety guard refuses to delete anything if the sitemap suddenly has fewer than 50% of the known articles, because a broken sitemap must not wipe the knowledge base. Each article has a sha256 content hash, so a changed `lastmod` with identical content costs nothing downstream.

**Parsing.** Only `article#article-body` is used. The breadcrumb gives category and folder. Navigation, scripts, videos and promo images (countdown timers, marketing banners) are dropped. Every remaining image becomes a marker in the text, so we know which paragraph it belongs to.

**Screenshots.** Many help articles say "click here" and show the answer only in the screenshot. Each screenshot goes to Claude with its surrounding paragraph and comes back as a schema-validated `ScreenshotReading` (description, exact UI labels, legibility). The description is placed **inline in the chunk** as `[Screenshot 3: …]`, so search and answers see the menu names that appear only in images. Descriptions are stored per image URL and reused when an article changes but the image does not, so a daily sync re-describes only new images. Images under 3 KB (icons) are skipped. The crawl itself ran without vision because no API key was available yet, so all 6,235 screenshots are queued for `backfill-images`. Model choice for vision is an open eval (EVALS.md §4).

**Chunks.** Split by heading, about 1,200 characters, packed paragraph by paragraph with a one-paragraph overlap. Every chunk starts with `Article title > Section heading` so it makes sense alone. Result: 10,820 chunks from 1,559 articles.

**Search.** Local embeddings (`BAAI/bge-small-en-v1.5`, 384-d) plus SQLite FTS5 BM25, combined with reciprocal rank fusion (k = 60), at most 2 chunks per article so one long page cannot fill the context. Local embeddings are free, private and quick (about 50 ms per query). The eval shows hybrid has the best mean reciprocal rank (0.83, against 0.81 for vector and 0.73 for keyword) and the most stable latency.

**Answering honestly.** Before any model call, a **relevance gate** (cosine ≥ 0.60) returns `insufficient_evidence` when nothing is close. I set the threshold by measuring: real questions scored 0.74–0.84 and off-topic ones at most 0.54. The eval then found its limit: an off-topic question that shares vocabulary ("SAP payroll export") scores 0.74. **The gate is a cheap first filter, not the decision.** Claude makes the final call with the `answer_v1` prompt: use only the numbered sources, cite every factual sentence, `answered` / `partial` / `insufficient_evidence`, and never promise anything about refunds or security. Code then checks the model: an "answered" result with no valid citation is downgraded to `partial`. Sources are wrapped as data and the prompt says instructions inside them are ignored (prompt injection).

**Human expert loop.** `insufficient_evidence` (or `escalate=true`) creates an expert task. Identical open questions are deduplicated. When the expert answers, the answer becomes an `expert` article (its own id range and URL scheme `expert://escalations/n`). It is chunked, embedded and indexed **immediately**, so the next person asking gets a cited answer, and the question is appended to the eval set so it is tested from then on.

**API.** `POST /query` (question, optional context, top_k, mode, model override, escalate) returns `request_id, status, answer, sources[] (title, url, relevance), images[], needs_human, escalation_id, latency_ms, usage {model, tokens, cost_usd}, prompt_version`. Other endpoints: `/health`, `/ingestion/run` (202, 409 if already running), `/ingestion/status`, `/escalations` (list, create, resolve), `/articles/{id}`. The service returns 503 if Claude is unreachable rather than an invented answer, validates input (422), and accepts an optional `X-API-Key`. Every query is logged with latency and cost.

## 3. Task 2: Inbox Agent

**Pipeline per email:** classify, then ask the KB (only when there is a product question), then draft, then guardrails, then a human.

1. **Classify** (Haiku by default: high volume, simple task) into how_to, troubleshooting, project_request, refund_cancellation, complaint, quote_request, follow_up or other, plus risk (low/medium/high), a one-line summary, the product question to send to the KB, and a `suspicious_instructions` flag for emails that try to instruct the assistant.
2. **Ask the Knowledge Brain** with that question. Its status and citations go into the draft prompt.
3. **Draft** (Opus by default: the reply is what the customer sees). Facts come only from the KB answer, with the source link. Money, refunds, prices and dates are never promised. Unsafe or unanswerable emails get a polite holding reply ("someone will reply within one business day").
4. **Guardrails in code**, independent of the model: regexes catch prices, refund promises, "approved/guarantee/compensation", committed dates and account actions. Categories in `NEVER_AUTONOMOUS` (refund_cancellation, complaint, quote_request, project_request), high risk, suspicious instructions, or a KB that is down or not "answered" each force human review and say why. A **rule floor** runs the keyword classifier too: it can raise the review bar, never lower it, so a refund, complaint, legal threat, quote, project request, follow-up or injection the rules see goes to a person even if the model called the email safe (added after an eval run where a model let a project follow-up through, see EVALS §2).
5. **Human review:** approve, edit, reject, or send to an expert. The edit distance between draft and final is stored.

**Learning from edits.** Edited reviews are collected. `POST /prompts/learn` asks Claude to turn them into short house-style rules and saves a **new, inactive** prompt version with a parent. A human activates it after checking its eval score, and rollback is activating the old version. Edit rate is tracked per prompt version, so we can see whether a version made things better. I chose explicit versions over silent self-modification because a bad lesson ("always offer a discount") must be reviewable and reversible.

**Autonomy rule.** For each category we count unchanged approvals in a row. At 20 the category becomes **eligible**, and then a human must switch it on: the system never promotes itself. Any edit, rejection or "this auto-sent reply was wrong" flag resets the streak to 0 and switches autonomy off. Even when it is on, a single email is sent alone only if its risk is low, no guardrail fired, and the category is not in `NEVER_AUTONOMOUS`. Every change is logged in `autonomy_log`, and the outbox has a unique key per email, so nothing is sent twice.

**Dataset.** 50 emails, written for this project, covering all categories and including a prompt-injection refund email. Each has expected category, risk, `needs_human`, facts it must mention and phrases it must not contain. 15 are a held-out test split.

## 4. Task 3: Meeting to Scope

**Agents** (each has one job and a pydantic output schema, validated on return):

| Agent | Input → output | Model (default) |
|---|---|---|
| Transcript Analyst | transcript section → requirements (REQ id, priority must/should/could, status confirmed/unclear/disputed, explicit vs inferred, **line numbers + exact quote**), decisions, constraints, open questions, client commitments | Opus |
| Merger | section results (+ approved baseline for follow-ups) → one deduplicated list, later statements win and conflicts are noted, removed ids | Opus |
| Feasibility | each requirement → asks the KB → existing configuration / existing with limitation / custom development / needs clarification, with source URLs | Haiku (many small calls) |
| Scope writer | requirements + feasibility → deliverables with testable acceptance criteria, exclusions, assumptions, dependencies, client responsibilities, risks | Opus |
| Estimator | scope → tasks with low / likely / high hours and reasoning | Opus |
| Proposal + Review | everything → client-ready Markdown; deterministic checks (every confirmed must/should requirement is delivered or excluded, nothing unclear became a deliverable, every deliverable has an estimate and acceptance criteria, low ≤ likely ≤ high) | Opus + code |

Prices are calculated **in code** from hours × rate, never by the model.

**Long transcripts.** Lines are numbered and split into about 6,000-character sections, with the last two lines repeated at the start of the next section so a question and its answer stay together. Sections are analysed in parallel and then merged. Every requirement carries line references, so a reviewer can check it against the transcript.

**Follow-ups and change detection.** A follow-up can only run once the first meeting's scope is **approved** (409 otherwise), because changes are always measured against what the client agreed, not against a draft. The merger receives the baseline requirements and must reuse their ids, give new needs `NEW-n` ids, and list dropped ids. Baseline items the meeting did not mention are carried over and marked "not re-confirmed". The change report lists added (each flagged **outside agreed scope: quote extra**), removed, modified (priority, status, wording), unchanged, the deadline before and after, and hours before and after. Stable ids make this a reliable comparison instead of a fuzzy text diff.

**Human approval.** Runs are drafts. `approve` needs a reviewer name, and a note if the review found issues. It supersedes the previous approved version, so history is kept. `GET /runs/{id}/proposal.md` is the only way a proposal leaves the system, and it refuses drafts.

## 5. Across all three

- **Two providers, one contract.** Claude is the default (`LLM_PROVIDER=claude`). Gemini is a second provider (`LLM_PROVIDER=gemini`, or any model name starting with `gemini`). Each task's single model-call function routes by model name to `messages.parse` or to a small Gemini adapter (`gemini.py`), which sends the same system prompt, user text and pydantic schema and returns the same validated object, token counts and errors. Claude's effort levels map to Gemini thinking levels; Gemini rate limits (429) and overload errors (5xx) are retried with back-off. Prompts, guardrails, gates and offline fallbacks are shared, so the providers differ only in the model. I added Gemini because no Claude API key was available for this project: it lets the real pipeline run and be measured, and the Claude path stays ready.
- **Offline mode** (`LLM_MODE=offline`, or no key): every model step has a simple rule-based fallback, so tests and demos run without spending money and the baseline in the evals is real. Offline outputs are labelled as such (`offline-extractive`, `(offline rule)`).
- **Structured outputs** everywhere (`messages.parse` or Gemini `response_schema`, both with the same pydantic schemas), so there is no regex parsing of model text and a schema mismatch is a clear error.
- **Cost and latency** are recorded per call (tokens × price table) and returned in API responses and eval CSVs.
- **Failure handling:** model errors (either provider) give 503 (KB) or a model error to the reviewer, never a fake answer. KB errors downgrade gracefully. The crawler retries and resumes.
- **Security:** `.env` is never committed. Every prompt treats retrieved text, emails and transcripts as data. Injection attempts are flagged and routed to a human.

## 6. Trade-offs and next steps

- **Screenshots before the key arrived:** the text index went live first and vision is a backfill. That is useful (search works today) but means image-only facts are missing until the backfill runs.
- **Gate vs model:** a stricter gate would block "SAP payroll" but also real questions. I kept 0.60 and rely on Claude for the final decision. Next step: a small reranker.
- **Learning by prompt rules** is transparent but limited; with more data I would add few-shot examples chosen from approved replies.
- **Estimation** depends on the model's sense of effort; next step is calibrating against real logged hours from past projects.
