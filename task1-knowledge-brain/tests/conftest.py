"""Test setup: a temporary database and a fake embedder (no model download, deterministic)."""

from __future__ import annotations

import dataclasses
import hashlib
import re

import numpy as np
import pytest

import kb.db
import kb.retrieval.search
from kb.config import settings
from kb.db import init_db


def fake_vector(text: str) -> np.ndarray:
    vec = np.zeros(384, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    test_settings = dataclasses.replace(settings, db_path=tmp_path / "kb.sqlite")
    monkeypatch.setattr(kb.db, "settings", test_settings)
    monkeypatch.setattr(kb.retrieval.search, "_index", kb.retrieval.search._VectorIndex())
    monkeypatch.setattr("kb.escalations.EVAL_FILE", tmp_path / "escalated_questions.jsonl")  # never touch the real eval set
    monkeypatch.setattr("kb.retrieval.embedder.embed_texts",
                        lambda texts: np.vstack([fake_vector(t) for t in texts]) if texts else np.zeros((0, 384), np.float32))
    monkeypatch.setattr("kb.retrieval.embedder.embed_query", fake_vector)
    init_db()
    yield tmp_path
