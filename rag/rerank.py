"""Reranking (Step 07): re-score a few search candidates with a cross-encoder.

Search embeds the question and the chunk separately and compares two vectors.
A cross-encoder reads them together as one text, so it can link "didn't use" to
"carried over". Nothing can be computed in advance, so it only sees ~20 candidates.
"""

import threading
from dataclasses import replace
from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder

from rag.chunking import Source

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"  # 91 MB, runs locally
CANDIDATES = 20  # how many search results the reranker sees
_lock = threading.Lock()  # one thread at a time: the API (Step 08) answers several at once


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    """Load the model once per process; the first use downloads it."""
    return CrossEncoder(RERANK_MODEL)


def rerank_scores(question: str, texts: list[str]) -> np.ndarray:
    """One relevance score per text. Raw model output: higher is better, roughly
    -11 to +11 and often negative, so it can't be compared with a cosine."""
    if not texts:
        return np.array([])
    with _lock:
        return load_reranker().predict([(question, text) for text in texts], show_progress_bar=False)


def rerank(question: str, sources: list[Source], top_k: int = 3) -> list[Source]:
    """Reorder sources by reading each one with the question; keep the best top_k.
    It can only reorder: a chunk the search missed can't come back."""
    scores = rerank_scores(question, [s.chunk.embedding_text for s in sources])
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [replace(sources[i], rerank_score=float(scores[i])) for i in order]
