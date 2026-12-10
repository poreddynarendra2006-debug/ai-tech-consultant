"""Local embeddings with a small open model (bge-small, 384 dims). Free, runs on CPU, no extra API key."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from kb.config import settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # recommended for bge queries


@lru_cache(maxsize=1)
def _model():  # loaded once, on first use
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model, device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    vecs = _model().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([QUERY_PREFIX + text])[0]
