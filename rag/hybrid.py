"""Hybrid search (Step 06): merge a meaning-based and a word-based ranking.

The raw scores can't simply be added: cosine is at most 1, BM25 has no upper limit.
Two ways around that:

  rrf       Reciprocal Rank Fusion ignores scores and uses positions only:
                score = sum over rankings of  weight / (k + rank)
            No tuning needed, but a chunk missing from one list loses a lot.
  weighted  Rescale each list's scores to 0-1 (min-max), then add them:
                score = dense_0to1 + keyword_weight * keyword_0to1
            Keeps "how much better", but needs a weight tuned on your own questions.
"""

from collections import defaultdict
from collections.abc import Hashable

MODES = ["dense", "keyword", "hybrid"]
FUSIONS = ["rrf", "weighted"]

Ranked = list[tuple[Hashable, float]]  # (id, score), best first


def rrf(rankings: list[list[Hashable]], k: int = 60, weights: list[float] | None = None) -> Ranked:
    """rankings: lists of ids, best first. Returns (id, fused score), best first.
    A larger k flattens the gap between rank 1 and rank 2, so agreement counts for more."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[Hashable, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            fused[item] += weight / (k + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)  # stable: ties keep first-seen order


def min_max(ranked: Ranked) -> dict[Hashable, float]:
    """Rescale scores so the best in the list is 1 and the worst is 0."""
    if not ranked:
        return {}
    values = [score for _, score in ranked]
    low, high = min(values), max(values)
    span = (high - low) or 1.0  # all equal: avoid dividing by zero
    return {item: (score - low) / span for item, score in ranked}


def weighted(dense: Ranked, keyword: Ranked, keyword_weight: float = 0.25) -> Ranked:
    """Score fusion. A chunk missing from a list gets 0 from that list."""
    d, kw = min_max(dense), min_max(keyword)
    fused = {item: d.get(item, 0.0) + keyword_weight * kw.get(item, 0.0) for item in {**d, **kw}}
    order = list(d) + [item for item in kw if item not in d]  # for stable ties
    return sorted(((item, fused[item]) for item in order), key=lambda pair: pair[1], reverse=True)


def combine(
    mode: str,
    dense: Ranked,
    keyword: Ranked,
    fusion: str = "rrf",
    rrf_k: int = 60,
    keyword_weight: float | None = None,
) -> list[Hashable]:
    """The final order of ids for a search mode. keyword_weight: how much BM25 counts
    next to dense (default 1.0 for rrf, 0.25 for weighted, the best on our dev questions)."""
    if mode == "dense":
        return [item for item, _ in dense]
    if mode == "keyword":
        return [item for item, _ in keyword]
    if mode != "hybrid":
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    if fusion == "rrf":
        weight = 1.0 if keyword_weight is None else keyword_weight
        fused = rrf([[i for i, _ in dense], [i for i, _ in keyword]], rrf_k, [1.0, weight])
    elif fusion == "weighted":
        fused = weighted(dense, keyword, 0.25 if keyword_weight is None else keyword_weight)
    else:
        raise ValueError(f"Unknown fusion {fusion!r}; expected one of {FUSIONS}")
    return [item for item, _ in fused]
