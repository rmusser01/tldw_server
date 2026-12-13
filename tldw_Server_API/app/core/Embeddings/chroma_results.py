"""Read Chroma get results from both ndarray- and list-returning SDKs."""

from collections.abc import Mapping
from typing import Any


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
