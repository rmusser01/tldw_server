"""Request-only local relevance for Updates. Never write a score or reorder a briefing."""

from __future__ import annotations

import asyncio
import os
import re
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException
from loguru import logger

from . import academic_handoff, academic_monitor, academic_workspace

if TYPE_CHECKING:
    from ..DB_Management.research_radar_ranking import RankingStore

HOLDOUT = 20
MIN_TRAINING = 5
TOP = 10


def _model() -> str:
    """Only an operator-chosen local Hugging Face model can receive titles."""
    model = os.getenv("RESEARCH_RADAR_RANKING_MODEL", "").strip()
    if (
        academic_monitor.enabled()
        and os.getenv("RESEARCH_RADAR_RANKING_ENABLED", "").lower() in {"true", "on", "yes", "1"}
        and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9_-][A-Za-z0-9._-]{0,95})?", model)
    ):
        return model
    return ""


def enabled() -> bool:
    """Advertise the experiment only when both gates and a local target are configured."""
    return bool(_model())


async def _embed(owner: str, model: str, titles: list[str]) -> list[list[float]]:
    """Use the existing governed runtime with no shared cache or remote fallback."""
    from ..Embeddings.provider_runtime import create_embeddings_batch_async

    return await create_embeddings_batch_async(
        texts=titles, provider="huggingface", model_id=model, metadata={"user_id": owner}, cache_scope_sensitive=True
    )


def evaluate(
    judged: list[dict[str, Any]], candidates: list[dict[str, Any]], vectors: list[list[float]], workspace_count: int
) -> dict[str, Any]:
    """Score the temporal holdout and candidates against just the older judgments.

    Vectors follow the input order, then optional selected Workspace titles.
    Stable ordering breaks every tie by discovery date and membership ID.
    """
    import numpy as np

    matrix = np.asarray(vectors, dtype=float)
    n = len(judged)
    if matrix.ndim != 2 or matrix.shape[0] != n + len(candidates) + workspace_count or not 0 < matrix.shape[1] <= 16384:
        raise ValueError("invalid_embedding_shape")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("invalid_embedding_norm")
    matrix = matrix / norms[:, None]
    training = matrix[HOLDOUT:n]
    targets = np.concatenate((matrix[:HOLDOUT], matrix[n : n + len(candidates)]))
    positive = np.array([r["feedback"] == "relevant" for r in judged[HOLDOUT:]], dtype=bool)
    similarity = np.clip(targets @ training.T, -1, 1)
    feedback = 0.5 + (similarity[:, positive].mean(axis=1) - similarity[:, ~positive].mean(axis=1)) / 4
    novelty = 1 - np.maximum(0, similarity.max(axis=1))
    workspace = None
    if workspace_count:
        workspace = np.clip(targets @ matrix[-workspace_count:].T, 0, 1).max(axis=1)
    score = 0.7 * feedback + 0.1 * novelty + 0.2 * (feedback if workspace is None else workspace)
    order = sorted(range(HOLDOUT), key=lambda i: -score[i])
    baseline = sum(r["feedback"] == "relevant" for r in judged[:TOP]) / TOP
    precision = sum(judged[i]["feedback"] == "relevant" for i in order[:TOP]) / TOP
    items = []
    if precision >= baseline:
        for i in sorted(range(HOLDOUT, len(score)), key=lambda i: -score[i])[:TOP]:
            items.append(
                {
                    **candidates[i - HOLDOUT],
                    "feedback_score": round(float(feedback[i]), 5),
                    "novelty_score": round(float(novelty[i]), 5),
                    "workspace_score": round(float(workspace[i]), 5) if workspace is not None else None,
                    "score": round(float(score[i]), 5),
                }
            )
    return {
        "status": "ranked" if precision >= baseline else "regressed",
        "precision_at_10": precision,
        "chronological_precision_at_10": baseline,
        "items": items,
    }


async def _workspace(owner: str, notes: Any, workspace_id: str | None, copies: list[int]) -> list[str]:
    """Fail closed on sharing, missing ownership or revoked reader grants."""
    if not await asyncio.to_thread(academic_handoff._media_allowed, owner, read_only=True):
        raise PermissionError("access_denied")
    if workspace_id is None:
        return []
    if (
        notes is None
        or not await asyncio.to_thread(academic_workspace.workspace_available, notes, workspace_id, owner_id=owner)
        or not await academic_workspace.workspace_private(owner, workspace_id)
    ):
        raise KeyError("workspace_unavailable")
    return await asyncio.to_thread(notes.workspace_store.ranking_source_titles, workspace_id, copies)


async def rank(ledger: RankingStore, watchlist_id: int, notes: Any, workspace_id: str | None) -> dict[str, Any]:
    """Compare the same twenty labeled works before releasing any candidate scores."""
    model = _model()
    if not model:
        raise KeyError("ranking_disabled")
    judged, candidates = await asyncio.to_thread(ledger.snapshot, watchlist_id)
    # The reader's imported copy of a tested paper would match that paper, whatever its title.
    copies = await asyncio.to_thread(ledger.imported_media, [row["id"] for row in judged + candidates])
    context = await _workspace(ledger.owner, notes, workspace_id, copies)
    titles = [row["title"][:256] for row in judged + candidates]
    # Do not reward a held-out work for matching its own source label.
    known = {title.strip().casefold() for title in titles}
    sources = [title for title in context if title.strip().casefold() not in known]
    result: dict[str, Any] = {
        "watchlist_id": watchlist_id,
        "workspace_id": workspace_id,
        "training_count": max(len(judged) - HOLDOUT, 0),
        "held_out_count": min(len(judged), HOLDOUT),
        "candidate_count": len(candidates),
        "workspace_count": len(sources),
        "items": [],
    }
    if len(judged) < HOLDOUT + MIN_TRAINING or any(
        len({r["feedback"] for r in sample}) < 2 for sample in (judged[:HOLDOUT], judged[HOLDOUT:])
    ):
        return {**result, "status": "insufficient"}
    if not candidates:
        return {**result, "status": "no_candidates"}
    try:
        vectors = await asyncio.wait_for(_embed(ledger.owner, model, titles + sources), timeout=30)
        evaluation = await asyncio.to_thread(evaluate, judged, candidates, vectors, len(sources))
    except (
        HTTPException,
        ImportError,
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        ArithmeticError,
        asyncio.TimeoutError,
    ) as exc:
        logger.warning("Radar ranking unavailable ({})", type(exc).__name__)
        # Counts also describe private memberships and Workspace contents.
        evaluation = {"status": "unavailable"}
    if (
        model != _model()
        or context != await _workspace(ledger.owner, notes, workspace_id, copies)
        or (judged, candidates) != await asyncio.to_thread(ledger.snapshot, watchlist_id)
    ):
        raise RuntimeError("stale_ranking")
    return {**result, **evaluation}
