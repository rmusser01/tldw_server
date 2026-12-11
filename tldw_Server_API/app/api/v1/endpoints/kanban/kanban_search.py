# app/api/v1/endpoints/kanban_search.py
"""
Kanban Search API endpoints.

Provides search functionality for Kanban cards including:
- FTS5 full-text search
- Optional vector/hybrid search (when ChromaDB is available)

Hybrid Search Scoring
---------------------
When hybrid search is enabled (requires ChromaDB), results are scored using a
weighted combination of full-text search (FTS) and vector similarity scores.

The scoring formula for cards found by both FTS and vector search is:
    hybrid_score = (FTS_WEIGHT * fts_score) + (VECTOR_WEIGHT * vector_score)

For cards found only by vector search (semantic match without keyword match),
the score is reduced:
    score = VECTOR_ONLY_WEIGHT * vector_score

Default weights prioritize keyword relevance (FTS) while incorporating
semantic similarity (vector):
- FTS_WEIGHT: 0.6 (60%) - Keyword matches are primary
- VECTOR_WEIGHT: 0.4 (40%) - Semantic similarity supplements FTS
- VECTOR_ONLY_WEIGHT: 0.3 (30%) - Pure semantic matches ranked lower

Vector totals count SQL-eligible, indexed cards. Hybrid totals count their union
with eligible lexical matches. Equal scores are ordered by ascending card ID.

These weights can be customized via environment variables:
- KANBAN_SEARCH_FTS_WEIGHT
- KANBAN_SEARCH_VECTOR_WEIGHT
- KANBAN_SEARCH_VECTOR_ONLY_WEIGHT
"""
import asyncio
import heapq
import os
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import (
    get_kanban_db_for_user,
    handle_kanban_db_error,
    kanban_rate_limit,
)
from tldw_Server_API.app.api.v1.utils.kanban import resolve_limit_offset
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.schemas.kanban_schemas import (
    PaginationInfo,
    SearchRequest,
    SearchResponse,
    SearchResultCard,
)
from tldw_Server_API.app.core.DB_Management.Kanban_DB import (
    KanbanDB,
    KanbanDBError,
)
from tldw_Server_API.app.core.Kanban.vector_search import (
    KanbanVectorSearch,
    is_vector_search_available,
)

# --- Search Scoring Configuration ---
# Weights for hybrid search scoring (configurable via environment variables)
#
# FTS_WEIGHT: Weight for full-text search score in hybrid mode.
#   Higher values prioritize keyword/phrase matches.
#   Default: 0.6 (60% weight on keyword matching)
#
# VECTOR_WEIGHT: Weight for vector similarity score in hybrid mode.
#   Higher values prioritize semantic similarity.
#   Default: 0.4 (40% weight on semantic matching)
#
# VECTOR_ONLY_WEIGHT: Multiplier for cards found only by vector search.
#   These cards matched semantically but had no keyword match.
#   Lower values rank pure semantic matches below keyword matches.
#   Default: 0.3 (semantic-only results get 30% of their vector score)
#
# Note: FTS_WEIGHT + VECTOR_WEIGHT should sum to 1.0 for normalized scoring.

def _get_float_env(key: str, default: float) -> float:
    """Get a float value from environment variable with fallback default."""
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning(f"Invalid float value for {key}: {value}, using default {default}")
        return default


FTS_WEIGHT = _get_float_env("KANBAN_SEARCH_FTS_WEIGHT", 0.6)
VECTOR_WEIGHT = _get_float_env("KANBAN_SEARCH_VECTOR_WEIGHT", 0.4)
VECTOR_ONLY_WEIGHT = _get_float_env("KANBAN_SEARCH_VECTOR_ONLY_WEIGHT", 0.3)


router = APIRouter(tags=["Kanban Search"])


# --- Helper for Exception Handling ---
def _handle_error(e: Exception) -> HTTPException:
    """Convert exceptions to appropriate HTTP responses."""
    return handle_kanban_db_error(e)


def _is_embeddings_refusal(exc: BaseException) -> bool:
    """A refusal is the answer in vector and hybrid modes (owner decision 8); only other failures fall back to FTS."""
    from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

    return is_embeddings_refusal(exc)


def _card_to_search_result(card: dict) -> SearchResultCard:
    """Convert a card dict to SearchResultCard schema."""
    return SearchResultCard(
        id=card["id"],
        uuid=card["uuid"],
        board_id=card["board_id"],
        board_name=card.get("board_name", ""),
        list_id=card["list_id"],
        list_name=card.get("list_name", ""),
        title=card["title"],
        description=card.get("description"),
        priority=card.get("priority"),
        due_date=card.get("due_date"),
        labels=card.get("labels", []),
        created_at=card["created_at"],
        updated_at=card["updated_at"],
        relevance_score=card.get("relevance_score"),
    )


def _execute_search(
    db: KanbanDB,
    query: str,
    board_id: Optional[int],
    label_ids: Optional[list[int]],
    priority: Optional[str],
    include_archived: bool,
    search_mode: str,
    limit: int,
    offset: int,
) -> SearchResponse:
    """
    Execute search and return SearchResponse.

    Centralizes the search execution logic shared between GET and POST endpoints.

    Args:
        db: KanbanDB instance
        query: Search query string
        board_id: Optional board ID filter
        label_ids: Optional list of label IDs (cards must have ALL)
        priority: Optional priority filter
        include_archived: Whether to include archived cards
        search_mode: Search mode (fts, vector, hybrid)
        limit: Maximum results
        offset: Offset for pagination

    Returns:
        SearchResponse with results and pagination info
    """
    # Get vector search if available (for vector/hybrid modes)
    vector_search: Optional[KanbanVectorSearch] = None
    if search_mode in ["vector", "hybrid"]:
        vector_search = db.get_vector_search()

    # Perform search based on mode
    if search_mode == "fts" or search_mode not in ["fts", "vector", "hybrid"]:
        cards, total = _perform_fts_search(
            db, query, board_id, label_ids, priority, include_archived, limit, offset
        )
        actual_mode = "fts"
    else:
        cards, total, actual_mode = _perform_ranked_search(
            db, vector_search, query, board_id, label_ids, priority, include_archived, limit, offset, search_mode
        )

    # Convert to response schema
    results = [_card_to_search_result(card) for card in cards]

    return SearchResponse(
        query=query,
        search_mode=actual_mode,
        results=results,
        pagination=PaginationInfo(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(results)) < total
        )
    )


def _perform_fts_search(
    db: KanbanDB,
    query: str,
    board_id: Optional[int],
    label_ids: Optional[list[int]],
    priority: Optional[str],
    include_archived: bool,
    limit: int,
    offset: int,
) -> tuple[list[dict[str, Any]], int]:
    """Perform FTS5 search."""
    return db.search_cards(
        query=query,
        board_id=board_id,
        label_ids=label_ids,
        priority=priority,
        include_archived=include_archived,
        limit=limit,
        offset=offset,
    )


# Exact totals cross two independent stores. Scan lightweight eligible IDs in bounded
# batches and fetch full card bodies/labels only for the winning page.
_SEARCH_BATCH_SIZE = 128


def _ranked_page(
    db: KanbanDB,
    vector_search: KanbanVectorSearch,
    query: str,
    board_id: int | None,
    label_ids: list[int] | None,
    priority: str | None,
    include_archived: bool,
    mode: str,
    limit: int,
    offset: int,
) -> tuple[list[dict[str, Any]], int, str] | None:
    """Return the exact eligible union count and hydrate only the highest-ranked page.

    SQLite owns lexical ranks and eligibility. Chroma owns index membership and similarity.
    Score lexical IDs in rank order first; then inspect only the eligible nonlexical IDs.
    An indexed semantic-only hit changes the total even when it cannot enter the page.
    """
    embedding = vector_search.embed_query(query)
    capacity = offset + limit
    winners: list[tuple[float, int]] = []
    total = 0
    has_vectors = False

    def offer(card_id: int, score: float) -> None:
        # Lower IDs win ties, including at a page boundary.
        candidate = (score, -card_id)
        if len(winners) < capacity:
            heapq.heappush(winners, candidate)
        else:
            heapq.heappushpop(winners, candidate)

    if mode == "hybrid":
        position = 0
        while True:
            rows, total = db.search_cards(
                query,
                board_id,
                label_ids,
                priority,
                include_archived,
                limit=_SEARCH_BATCH_SIZE,
                offset=position,
                ids_only=True,
            )
            if not rows:
                break
            ids = [row["id"] for row in rows]
            semantic = vector_search.score_card_ids(embedding, ids, board_id, priority)
            has_vectors |= bool(semantic)
            for rank, cid in enumerate(ids, position):
                offer(cid, FTS_WEIGHT * (1.0 - rank / total) + VECTOR_WEIGHT * semantic.get(cid, 0.0))
            position += len(rows)
            if position >= total:
                break
            # Normalized similarity is at most 1. For negative FTS weights, 0 bounds
            # the remaining lexical contributions. Equality still requires resolving ties.
            upper = max(0.0, FTS_WEIGHT * (1.0 - position / total)) + max(0.0, VECTOR_WEIGHT)
            if has_vectors and len(winners) == capacity and upper < winners[0][0]:
                break

    weight = VECTOR_ONLY_WEIGHT if mode == "hybrid" else 1.0
    for ids in db.search_card_id_batches(
        board_id,
        label_ids,
        priority,
        include_archived,
        batch_size=_SEARCH_BATCH_SIZE,
        exclude_query=query if mode == "hybrid" else None,
    ):
        # The SQL batches arrive in ascending ID order, so the first ID is the best
        # possible tie breaker. Count-only lookups transfer IDs and calculate no distances.
        best_possible = (max(0.0, weight), -ids[0])
        if has_vectors and len(winners) == capacity and best_possible <= winners[0]:
            total += vector_search.count_indexed_cards(ids, board_id, priority)
        else:
            semantic = vector_search.score_card_ids(embedding, ids, board_id, priority)
            has_vectors |= bool(semantic)
            total += len(semantic)
            for cid, similarity in semantic.items():
                offer(cid, weight * similarity)

    if not has_vectors:
        return None
    selected = sorted(winners, reverse=True)[offset:]
    ranked_ids = [-neg_id for _, neg_id in selected]
    by_id = {
        card["id"]: card
        for card in db.get_cards_by_ids(
            card_ids=ranked_ids,
            include_deleted=False,
            include_archived=include_archived,
        )
    }
    cards = [dict(by_id[-neg_id], relevance_score=score) for score, neg_id in selected if -neg_id in by_id]
    return cards, total, mode


def _perform_ranked_search(
    db: KanbanDB,
    vector_search: KanbanVectorSearch | None,
    query: str,
    board_id: int | None,
    label_ids: list[int] | None,
    priority: str | None,
    include_archived: bool,
    limit: int,
    offset: int,
    mode: str,
) -> tuple[list[dict[str, Any]], int, str]:
    """Use the requested FTS page for an empty/unavailable index or ordinary provider failure."""
    if vector_search is not None and vector_search.available:
        try:
            page = _ranked_page(
                db, vector_search, query, board_id, label_ids, priority, include_archived, mode, limit, offset
            )
            if page is not None:
                return page
        except Exception as exc:
            if _is_embeddings_refusal(exc):
                raise
            if mode == "vector":
                logger.warning("Vector search failed, falling back to FTS")
            else:
                logger.warning("Hybrid search failed, using FTS only")
    cards, total = _perform_fts_search(db, query, board_id, label_ids, priority, include_archived, limit, offset)
    return cards, total, "fts"


@router.get(
    "/search",
    response_model=SearchResponse,
    summary="Search cards",
    description="Search cards using FTS5 full-text search.",
    dependencies=[Depends(kanban_rate_limit("kanban.search"))]
)
async def search_cards_get(
    q: str = Query(..., min_length=1, max_length=500, description="Search query"),
    board_id: Optional[int] = Query(None, description="Filter by board ID"),
    label_ids: Optional[str] = Query(None, description="Comma-separated label IDs"),
    priority: Optional[str] = Query(None, description="Filter by priority"),
    include_archived: bool = Query(False, description="Include archived cards"),
    search_mode: str = Query("fts", description="Search mode: fts, vector, or hybrid"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results"),
    offset: int = Query(0, ge=0, description="Results to skip"),
    page: Optional[int] = Query(None, ge=1, description="Legacy page number (1-indexed)"),
    per_page: Optional[int] = Query(None, ge=1, le=100, description="Legacy page size"),
    db: KanbanDB = Depends(get_kanban_db_for_user)
) -> SearchResponse:
    """
    Search cards using keyword query.

    - **q**: Search query (required)
    - **board_id**: Optional board ID to filter results
    - **label_ids**: Comma-separated label IDs (cards must have ALL)
    - **priority**: Filter by priority (low, medium, high, urgent)
    - **include_archived**: Include archived cards in results
    - **search_mode**: fts (default), vector, or hybrid
    - **limit**: Maximum results (max 100)
    - **offset**: Results to skip

    Note: Vector and hybrid search modes require ChromaDB integration.
    If unavailable, falls back to FTS.
    """
    try:
        # Parse label_ids from comma-separated string
        parsed_label_ids: Optional[list[int]] = None
        if label_ids:
            parsed_label_ids = [int(lid.strip()) for lid in label_ids.split(",")]

        limit, offset = resolve_limit_offset(limit=limit, offset=offset, page=page, per_page=per_page)

        # Vector and hybrid modes embed through the runtime's blocking bridge: off the event loop.
        return await asyncio.to_thread(
            _execute_search,
            db=db,
            query=q,
            board_id=board_id,
            label_ids=parsed_label_ids,
            priority=priority,
            include_archived=include_archived,
            search_mode=search_mode,
            limit=limit,
            offset=offset,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid label_ids format: {str(e)}"
        ) from e
    except KanbanDBError as e:
        raise map_db_error_to_http(e, default_detail="Failed to search cards") from e
    except HTTPException:
        raise  # an embeddings refusal from vector or hybrid mode
    except Exception as e:
        raise _handle_error(e) from e
@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Search cards (POST)",
    description="Search cards using FTS5 full-text search with request body.",
    dependencies=[Depends(kanban_rate_limit("kanban.search"))]
)
async def search_cards_post(
    request: SearchRequest,
    db: KanbanDB = Depends(get_kanban_db_for_user)
) -> SearchResponse:
    """
    Search cards using keyword query (POST version with request body).

    This endpoint accepts the same parameters as the GET version but in the request body.
    Useful for complex queries or when query parameters are too long.
    """
    try:
        return await asyncio.to_thread(
            _execute_search,
            db=db,
            query=request.query,
            board_id=request.board_id,
            label_ids=request.label_ids,
            priority=request.priority,
            include_archived=request.include_archived,
            search_mode=request.search_mode,
            limit=request.limit,
            offset=request.offset,
        )
    except KanbanDBError as e:
        raise map_db_error_to_http(e, default_detail="Failed to search cards") from e
    except HTTPException:
        raise  # an embeddings refusal from vector or hybrid mode
    except Exception as e:
        raise _handle_error(e) from e
@router.get(
    "/search/status",
    summary="Get search status",
    description="Get the status of search capabilities and scoring configuration.",
    dependencies=[Depends(kanban_rate_limit("kanban.search.status"))]
)
async def search_status(
    db: KanbanDB = Depends(get_kanban_db_for_user)
) -> dict[str, Any]:
    """
    Get the status of search capabilities.

    Returns information about which search modes are available and
    the current hybrid search scoring weights.
    """
    vector_search = db.get_vector_search()
    vector_enabled = bool(vector_search and vector_search.available)
    vector_backend = is_vector_search_available()
    return {
        "fts_available": True,  # Always available (SQLite FTS5)
        "vector_available": vector_enabled,
        "vector_backend_available": vector_backend,
        "hybrid_available": vector_enabled,
        "default_mode": "fts",
        "supported_modes": ["fts", "vector", "hybrid"],
        "scoring_weights": {
            "fts_weight": FTS_WEIGHT,
            "vector_weight": VECTOR_WEIGHT,
            "vector_only_weight": VECTOR_ONLY_WEIGHT,
        },
    }
