"""Read Chroma results from both ndarray- and list-returning SDKs, and search small sets exactly."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, TypeVar, cast
from weakref import WeakKeyDictionary, WeakValueDictionary

import numpy as np

from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

if TYPE_CHECKING:
    from chromadb.api.types import QueryResult

# ponytail: larger sets keep Chroma's approximate index, which can miss passages. Raise this if exact ranking of
# more vectors is fast enough: reading 1,000 vectors of 384 numbers took about 0.1 s on a busy laptop.
EXACT_SEARCH_LIMIT = 1_000

T = TypeVar("T")
# Long enough for a queue of ordinary searches; a store stuck for longer must not park every later request.
STORE_QUEUE_TIMEOUT_S = 60.0
_QUEUES: WeakKeyDictionary[asyncio.AbstractEventLoop, WeakValueDictionary[str, asyncio.Lock]] = WeakKeyDictionary()


async def queue_store_work(owner: object, work: Callable[[], T], client: Any = None) -> T:
    """Run work on one owner's vector store in a worker thread, one piece at a time, in one opening of the store.

    A store admits one thread at a time and gives up on its lock after a few seconds. Requests that arrive
    together wait here instead, for up to ``STORE_QUEUE_TIMEOUT_S``.
    """
    session = getattr(client, "session", None)

    def run() -> T:
        with session if isinstance(session, AbstractContextManager) else nullcontext():
            return work()

    gate = _QUEUES.setdefault(asyncio.get_running_loop(), WeakValueDictionary()).setdefault(str(owner), asyncio.Lock())
    try:
        async with asyncio.timeout(STORE_QUEUE_TIMEOUT_S):
            await gate.acquire()
    except TimeoutError:
        raise ChromaStorageError("vector_busy", retryable=True) from None
    # The thread of a cancelled request runs on, so its place is free only once the thread is done.
    running = asyncio.ensure_future(asyncio.to_thread(run))
    running.add_done_callback(lambda _: gate.release())
    # Nobody is left to read its error either, and the event loop would log that in full.
    running.add_done_callback(lambda done: done.cancelled() or done.exception())
    return await asyncio.shield(running)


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
    # Outside a session, rows can still come and go between these reads.
    rows = collection.get(where=where, limit=EXACT_SEARCH_LIMIT + 1, include=["embeddings"])
    ids = rows["ids"]
    vectors = np.asarray(embedding_rows(rows), dtype=np.float32)
    # Chroma reports an empty or mismatched search in its own words.
    if (len(ids) > EXACT_SEARCH_LIMIT or vectors.ndim != 2 or len(vectors) != len(ids)
            or any(len(query) != vectors.shape[1] for query in query_embeddings)):
        return None
    scores = [_distances(vectors, np.asarray(query, dtype=np.float32), space) for query in query_embeddings]
    orders = [np.argsort(score, kind="stable")[:n_results].tolist() for score in scores]
    result: dict[str, Any] = dict.fromkeys(("embeddings", "documents", "uris", "data", "metadatas", "distances"))
    result["ids"] = [[ids[row] for row in order] for order in orders]
    if "embeddings" in include:
        result["embeddings"] = [[rows["embeddings"][row] for row in order] for order in orders]
    columns = [field for field in include if field not in {"distances", "embeddings"}]
    if columns:
        # Read the text of the nearest rows only.
        nearest = collection.get(ids=list(dict.fromkeys(id_ for found in result["ids"] for id_ in found)), include=columns)
        place = {id_: row for row, id_ in enumerate(nearest["ids"])}
        if any(id_ not in place for found in result["ids"] for id_ in found):
            return None
        for field in columns:
            result[field] = [[nearest[field][place[id_]] for id_ in found] for found in result["ids"]]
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
