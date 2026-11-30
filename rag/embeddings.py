"""Embeddings and similarity search (Step 01)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"


@dataclass
class SearchResult:
    rank: int
    score: float
    text: str


@lru_cache(maxsize=2)
def load_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Load the model once per process; later calls reuse it."""
    return SentenceTransformer(model_name)


def embed(texts: list[str], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """Turn texts into unit-length vectors, shape (len(texts), dimensions)."""
    return load_model(model_name).encode(texts, normalize_embeddings=True)


def search(
    question: str,
    passages: list[str],
    top_k: int = 3,
    model_name: str = DEFAULT_MODEL,
) -> list[SearchResult]:
    """Rank passages by cosine similarity to the question, best first."""
    passage_vectors = embed(passages, model_name)
    question_vector = embed([question], model_name)[0]

    # Vectors are unit length, so the dot product equals cosine similarity.
    scores = passage_vectors @ question_vector

    order = np.argsort(-scores)[:top_k]
    return [
        SearchResult(rank=i + 1, score=float(scores[j]), text=passages[j])
        for i, j in enumerate(order)
    ]


def similarity(text_a: str, text_b: str, model_name: str = DEFAULT_MODEL) -> float:
    """Cosine similarity between two texts."""
    a, b = embed([text_a, text_b], model_name)
    return float(a @ b)
