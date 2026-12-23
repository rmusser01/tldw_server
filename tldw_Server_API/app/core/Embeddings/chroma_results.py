"""Read Chroma results from both ndarray- and list-returning SDKs, and search small sets exactly."""

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from chromadb.api.types import QueryResult

# ponytail: larger sets keep Chroma's approximate index, which can miss passages. Raise this if exact ranking of
# more vectors is fast enough: reading 1,000 vectors of 384 numbers took about 0.1 s on a busy laptop.
EXACT_SEARCH_LIMIT = 1_000


def index_space(collection: Any) -> str | None:
    """Return the distance metric of a real Chroma index, or None for other collections."""
    configuration = getattr(collection, "configuration", None)
    if isinstance(configuration, dict):
        for index_kind in ("hnsw", "spann"):
            index = configuration.get(index_kind)
            if isinstance(index, dict) and index.get("space"):
                return str(index["space"])
    return None


def _distances(vectors: Any, query: Any, space: str) -> Any:
    """Calculate the distances Chroma reports: squared L2, cosine, or inner product."""
    if space == "l2":
        return ((vectors - query) ** 2).sum(axis=1)
    if space == "cosine":
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-30)
        query = query / (np.linalg.norm(query) + 1e-30)
    return 1 - vectors @ query


def _rank_exactly(
    collection: Any,
    query_embeddings: Sequence[Sequence[float]],
    n_results: int,
    where: dict[str, Any] | None,
    include: Sequence[str],
) -> "QueryResult | None":
    """Rank every match by its true distance, or return None to leave the search to Chroma."""
    space = index_space(collection)
    if space not in {"l2", "cosine", "ip"} or n_results < 1:
        return None
    if len(collection.get(where=where, limit=EXACT_SEARCH_LIMIT + 1, include=[])["ids"]) > EXACT_SEARCH_LIMIT:
        return None
    columns = [field for field in include if field not in {"distances", "embeddings"}]
    rows = collection.get(where=where, include=["embeddings", *columns])
    vectors = np.asarray(embedding_rows(rows), dtype=np.float32)
    # Chroma reports an empty or mismatched search in its own words.
    if vectors.ndim != 2 or any(len(query) != vectors.shape[1] for query in query_embeddings):
        return None
    scores = [_distances(vectors, np.asarray(query, dtype=np.float32), space) for query in query_embeddings]
    orders = [np.argsort(score, kind="stable")[:n_results].tolist() for score in scores]
    result: dict[str, Any] = dict.fromkeys(("embeddings", "documents", "uris", "data", "metadatas", "distances"))
    for field in ("ids", *include):
        if field != "distances":
            result[field] = [[rows[field][row] for row in order] for order in orders]
    if "distances" in include:
        result["distances"] = [score[order].tolist() for score, order in zip(scores, orders, strict=True)]
    return cast("QueryResult", {**result, "included": list(include)})


def query_nearest(
    collection: Any,
    query_embeddings: Sequence[Sequence[float]],
    n_results: int,
    where: dict[str, Any] | None,
    include: Sequence[str],
) -> "QueryResult":
    """Query a collection, ranking every match exactly when there are few enough.

    Chroma's index is approximate, and the app rebuilds part of it each time it opens the store. A rebuilt index can
    leave passages out, or return the requested number with a worse passage in place of a better one, and reports
    neither. Results keep the shape of ``collection.query``.
    """
    # Outside a session, the app's collections reopen the store for every call.
    session = getattr(collection, "session", None)
    with session if isinstance(session, AbstractContextManager) else nullcontext():
        exact = _rank_exactly(collection, query_embeddings, n_results, where, include)
        if exact is not None:
            return exact
        return cast("QueryResult", collection.query(
            query_embeddings=query_embeddings, n_results=n_results, where=where, include=include))


def embedding_rows(result: Mapping[str, Any]) -> Any:
    """Return the requested rows without truth-testing or copying a native matrix."""
    rows = result.get("embeddings")
    return () if rows is None else rows


def vector_page_items(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert one fully included get page to the vector-store copy contract."""
    ids = result["ids"]
    vectors = embedding_rows(result)
    documents = result.get("documents")
    metadatas = result.get("metadatas")
    count = len(ids)
    if len(vectors) != count or any(
        column is not None and len(column) != count for column in (documents, metadatas)
    ):
        raise ValueError("Incomplete Chroma vector page")
    if len(set(ids)) != count:
        raise ValueError("Duplicate ID in Chroma vector page")
    items = []
    for index, vector_id in enumerate(ids):
        row = vectors[index]
        if not isinstance(vector_id, str) or not vector_id or row is None or isinstance(row, (str, bytes)):
            raise ValueError("Invalid Chroma vector row")
        vector = row.tolist() if hasattr(row, "tolist") else list(row)
        if not isinstance(vector, list):
            raise ValueError("Invalid Chroma vector row")
        document = documents[index] if documents is not None else None
        if document is not None and not isinstance(document, str):
            raise ValueError("Invalid document in Chroma vector page")
        items.append({
            "id": vector_id,
            "vector": vector,
            "content": document or "",
            "metadata": (metadatas[index] or {}) if metadatas is not None else {},
        })
    return items
