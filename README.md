# AI Tech Consultant: Knowledge Brain, Inbox Agent, Meeting to Scope

Three connected services for a web agency that builds directory sites on **Brilliant Directories**. Claude is the default model in all three. Gemini can be switched in with one setting (see below).

| Folder | What it does | Port |
|---|---|---|
| `task1-knowledge-brain/` | Crawls the whole help center (1,559 articles, 6,235 screenshots) and answers questions with citations. Says "I don't know" when it has no evidence. Unanswered questions go to a human expert, and the expert's answer goes back into the knowledge base. | 8001 |
| `task2-inbox-agent/` | Classifies customer emails, asks the Knowledge Brain, and drafts a reply. A human approves, edits or rejects it. The agent learns house style from edits. A category can only send on its own after 20 unchanged approvals in a row. | 8002 |
| `task3-meeting-to-scope/` | A team of agents turns meeting transcripts into requirements, a feasibility check (via the Knowledge Brain), scope, an hour estimate and a proposal. Follow-up meetings get a change report against the approved baseline. Nothing goes out without approval. | 8003 |
| `portal/` | **Consultant Console**: one front end for all three (Home dashboard, Knowledge, Inbox, Scope). It only forwards requests to the three APIs and has no logic of its own. | **8000** |

All three are Python 3.12+ with FastAPI, and each has a small web screen at `/` and API docs at `/docs`. Task 2 and Task 3 talk to Task 1 only over HTTP.

## Run it

```bash
python run.py setup              # creates .venv, installs everything, creates .env from .env.example
# put ANTHROPIC_API_KEY=... in .env (or GEMINI_API_KEY=... plus LLM_PROVIDER=gemini); never commit it
python run.py ingest             # crawls the help center (polite and resumable; later runs fetch only changed pages)
python run.py                    # starts all three services + the Consultant Console -> open http://localhost:8000
python run.py test               # 46 tests
python run.py eval               # all evals -> */evaluation/results/*.csv
```

Without an API key everything still runs in **offline mode**: extractive answers, keyword classification, rule-based scoping. That mode exists so the system can be tested, and it is the baseline in EVALS.md. With a key (`LLM_MODE=auto`, the default), the model does the work: Claude by default, or Gemini with `LLM_PROVIDER=gemini` (same prompts, same schemas, same checks). Any model name starting with `gemini` is sent to Gemini, so the evals can compare both. Screenshot understanding needs a key: run `python -m kb.cli backfill-images` once it is set.

## Documents

- [DESIGN.md](DESIGN.md): architecture, decisions and trade-offs
- [EVALS.md](EVALS.md): test sets, model comparison (quality, cost, speed), failures
- [AI_LOG.md](AI_LOG.md): how I worked with AI: my best prompts and one AI answer I rejected
- Demo video (10 min): [Google Drive](https://drive.google.com/file/d/1p_B2Ijv8JIIF2-Yn4hri2fr7JhgRTx5-/view?usp=sharing)
- Project page: https://poreddynarendra2006-debug.github.io/ai-tech-consultant/

## Notes

- `task3-meeting-to-scope/transcripts/` holds three role-play client meetings (a first meeting, a second client, and a follow-up with changes) written for this project in the required transcript format. The evals in EVALS.md run on them.
- `task2-inbox-agent/data/emails.json`: the 50 test emails, written for this project and labelled with expected outcomes.
- Crawled data and databases (`*/data/*.sqlite`) are not committed. `python run.py ingest` rebuilds them.
