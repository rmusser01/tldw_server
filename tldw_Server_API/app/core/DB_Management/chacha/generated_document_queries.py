"""Read aggregate statistics from the current user's generated documents."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def generation_statistics(db: CharactersRAGDB) -> dict[str, Any]:
    """Compute the summary and both count distributions in one database snapshot."""
    if db.backend_type == BackendType.POSTGRESQL:
        cursor = db.execute_query(
            """
            WITH scoped AS (
                SELECT document_type, provider, model, generation_time_ms, token_count, created_at
                FROM generated_documents
                WHERE client_id = ?
            ), summary AS (
                SELECT COUNT(*) AS total_documents,
                       COALESCE(AVG(generation_time_ms), 0) AS average_generation_time_ms,
                       SUM(token_count) AS total_tokens_used,
                       MAX(created_at) AS last_generated,
                       (SELECT model FROM scoped
                        GROUP BY model ORDER BY COUNT(*) DESC, model ASC LIMIT 1) AS most_used_model
                FROM scoped
            ), counts AS (
                SELECT 'type' AS dimension, document_type AS name, COUNT(*) AS amount
                FROM scoped GROUP BY document_type
                UNION ALL
                SELECT 'provider', provider, COUNT(*) FROM scoped GROUP BY provider
            )
            SELECT summary.*, counts.dimension, counts.name, counts.amount
            FROM summary LEFT JOIN counts ON TRUE
            """,
            (db.client_id,),
            read_only=True,
            log_params=False,
        )
    else:
        cursor = db.execute_query(
            """
            WITH summary AS (
                SELECT COUNT(*) AS total_documents,
                       COALESCE(AVG(generation_time_ms), 0) AS average_generation_time_ms,
                       SUM(token_count) AS total_tokens_used,
                       MAX(created_at) AS last_generated,
                       (SELECT model FROM generated_documents
                        GROUP BY model ORDER BY COUNT(*) DESC, model ASC LIMIT 1) AS most_used_model
                FROM generated_documents
            ), counts AS (
                SELECT 'type' AS dimension, document_type AS name, COUNT(*) AS amount
                FROM generated_documents GROUP BY document_type
                UNION ALL
                SELECT 'provider', provider, COUNT(*) FROM generated_documents GROUP BY provider
            )
            SELECT summary.*, counts.dimension, counts.name, counts.amount
            FROM summary LEFT JOIN counts ON TRUE
            """,
            read_only=True,
        )
    # The summary also supplies one row for an empty database.
    rows = cursor.fetchall()
    first = rows[0]
    tokens = first["total_tokens_used"] or 0
    return {
        "total_documents": first["total_documents"],
        "by_type": {row["name"]: row["amount"] for row in rows if row["dimension"] == "type"},
        "by_provider": {row["name"]: row["amount"] for row in rows if row["dimension"] == "provider"},
        "average_generation_time_ms": first["average_generation_time_ms"],
        "total_tokens_used": tokens if tokens > 0 else None,
        "last_generated": first["last_generated"],
        "most_used_model": first["most_used_model"],
    }
