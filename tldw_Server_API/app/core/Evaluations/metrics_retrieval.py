"""Binary retrieval metrics at the requested identity and cutoff."""

from __future__ import annotations

import math
from collections.abc import Iterator


def unique_ranking(ranked_ids: list[str], k: int) -> Iterator[str]:
    """Yield the first k distinct retrieved identities in original rank order."""
    seen: set[str] = set()
    for identity in ranked_ids:
        if len(seen) >= k:
            break
        if identity not in seen:
            seen.add(identity)
            yield identity


def hit_at_k(ranked_ids: list[str], gt_ids: list[str], k: int) -> float:
    return float(not set(map(str, gt_ids)).isdisjoint(unique_ranking(ranked_ids, k)))


def recall_at_k(ranked_ids: list[str], gt_ids: list[str], k: int) -> float:
    relevant = set(map(str, gt_ids))
    return len(relevant.intersection(unique_ranking(ranked_ids, k))) / len(relevant) if relevant else 0.0


def mrr(ranked_ids: list[str], gt_ids: list[str], k: int) -> float:
    relevant = set(map(str, gt_ids))
    for rank, identity in enumerate(unique_ranking(ranked_ids, k), 1):
        if identity in relevant:
            return 1.0 / rank
    return 0.0


def ndcg(ranked_ids: list[str], gt_ids: list[str], k: int) -> float:
    """Binary NDCG for distinct ranked identities and distinct relevance labels."""
    relevant = set(map(str, gt_ids))
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, identity in enumerate(unique_ranking(ranked_ids, k), 1)
        if identity in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def resolve_hybrid_alpha(value: float | None) -> float:
    """Resolve the optional vector weight used in evaluation retrieval requests."""
    alpha = 0.7 if value is None else float(value)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("hybrid_alpha must be between 0 and 1")
    return alpha
