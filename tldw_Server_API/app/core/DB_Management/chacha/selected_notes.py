"""Bounded selected-note queries for the local SQLite retrieval fallback."""

from collections.abc import Callable
from typing import Any

NOTE_ID_BATCH_SIZE = 500


def read_selected_notes(
    execute: Callable[[str, tuple[Any, ...]], list[dict[str, Any]]],
    ids: list[str],
    notebook_id: int | None,
) -> list[dict[str, Any]]:
    """Project a single batch through the retriever's existing guarded executor."""
    if not ids:
        return []
    if len(ids) > NOTE_ID_BATCH_SIZE:
        raise ValueError("Selected note batch exceeds the parameter budget")
    placeholders = ",".join("?" for _ in ids)
    sql = f"""SELECT n.id, n.title, n.content, n.created_at, n.last_modified AS updated_at
              FROM notes n WHERE n.deleted = 0 AND n.id IN ({placeholders})"""  # nosec B608 - placeholders only
    params: tuple[Any, ...] = tuple(ids)
    if notebook_id is not None:
        sql += " AND n.notebook_id = ?"
        params += (notebook_id,)
    return execute(sql, params)
