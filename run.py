"""One command for everything.

  python run.py setup            create .venv and install dependencies
  python run.py ingest [--limit N]  crawl the help center into the Knowledge Brain (resumable)
  python run.py                  start all three services + the Consultant Console front end on http://localhost:8000
  python run.py test             run every task's tests
  python run.py eval             run every task's evals (offline baseline unless a Claude or Gemini key is set)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SERVICES = [
    ("Knowledge Brain", "task1-knowledge-brain", "kb.api:app", 8001),
    ("Inbox Agent", "task2-inbox-agent", "inbox.api:app", 8002),
    ("Scope Builder", "task3-meeting-to-scope", "scoping.api:app", 8003),
]
PORTAL = ("Consultant Console", ".", "portal.server:app", 8000)  # one front end for all three (no logic of its own)


def python() -> str:
    return str(PY) if PY.exists() else sys.executable


def sh(args: list[str], cwd: Path = ROOT) -> int:
    print(f"$ {' '.join(args)}  (in {cwd.name})", flush=True)
    return subprocess.call(args, cwd=cwd)


def setup() -> int:
    if not PY.exists():
        venv.create(VENV, with_pip=True)
    rc = sh([python(), "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    if not (ROOT / ".env").exists():
        (ROOT / ".env").write_text((ROOT / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
        print("Created .env from .env.example - put ANTHROPIC_API_KEY (or GEMINI_API_KEY + LLM_PROVIDER=gemini) there. Never commit it.")
    return rc


def ingest(extra: list[str]) -> int:
    return sh([python(), "-m", "kb.cli", "ingest", *extra], ROOT / SERVICES[0][1])


def test() -> int:
    rc = 0
    for _, folder, _, _ in SERVICES:
        rc |= sh([python(), "-m", "pytest", "-q", "-p", "no:cacheprovider"], ROOT / folder)
    return rc


def evals() -> int:
    print("Evals call the Knowledge Brain over HTTP: start it first with `python run.py` in another terminal.")
    rc = sh([python(), "-m", "evaluation.run_eval", "--answers"], ROOT / "task1-knowledge-brain")
    rc |= sh([python(), "-m", "evaluation.run_eval"], ROOT / "task2-inbox-agent")
    rc |= sh([python(), "-m", "evaluation.run_eval"], ROOT / "task3-meeting-to-scope")
    return rc


def _up(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def start() -> int:
    procs = []
    for name, folder, app, port in SERVICES + [PORTAL]:
        if _up(port):
            print(f"{name}: already running on http://localhost:{port}")
            continue
        procs.append(subprocess.Popen([python(), "-m", "uvicorn", app, "--port", str(port)], cwd=ROOT / folder))
    deadline = time.time() + 180  # first start loads the embedding model
    while time.time() < deadline and not all(_up(p) for *_, p in SERVICES + [PORTAL]):
        time.sleep(1)
    for name, _, _, port in SERVICES + [PORTAL]:
        print(f"{'OK ' if _up(port) else 'DOWN'} {name:16} http://localhost:{port}   (API docs: /docs)")
    print(f"\nOpen the Consultant Console: http://localhost:{PORTAL[3]}\nPress Ctrl+C to stop.")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
    return 0


def main() -> int:
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("start", [])
    actions = {"setup": setup, "start": start, "test": test, "eval": evals, "ingest": lambda: ingest(rest)}
    if cmd not in actions:
        print(__doc__)
        return 2
    return actions[cmd]()


if __name__ == "__main__":
    sys.exit(main())
