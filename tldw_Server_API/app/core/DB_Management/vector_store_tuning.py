"""Persist pgvector query tuning alongside the owner's vector store catalog."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from contextlib import closing
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.Embeddings.vector_store_meta_db import _connect

if TYPE_CHECKING:
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig


def _scope(config: VectorStoreConfig) -> str:
    """Identify a target independently of adapter dimension, pooling and credentials."""
    params = config.connection_params
    if dsn := params.get("dsn"):
        # Let libpq interpret both URI and key/value DSNs. Keep passwords out
        # of the digest so changing credentials never creates a new scope.
        parse: Callable[[str], Mapping[str, object]]
        parse_error: type[Exception]
        try:
            from psycopg import ProgrammingError
            from psycopg.conninfo import conninfo_to_dict
        except ImportError:  # Same optional driver fallback as the pgvector adapter.
            from psycopg2 import ProgrammingError as LegacyProgrammingError
            from psycopg2.extensions import parse_dsn

            parse, parse_error = parse_dsn, LegacyProgrammingError
        else:
            parse, parse_error = conninfo_to_dict, ProgrammingError

        try:
            target = parse(dsn)
        except parse_error:
            raise ValueError("Invalid pgvector target configuration.") from None
    else:
        target = {**params, "dbname": params.get("database")}
    scope = {
        key: str(target.get(key) or "")
        for key in ("service", "host", "hostaddr", "port", "dbname", "user", "sslmode", "options")
    }
    scope["prefix"] = config.collection_prefix
    scope["metric"] = config.distance_metric
    scope["default"] = str(params.get("hnsw_ef_search", 64))
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()


def get_ef_search(config: VectorStoreConfig) -> int | None:
    """Read without creating a table for installations that have never set an override."""
    with closing(_connect(config.user_id)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pgvector_search_settings'"
        ).fetchone():
            return None
        row = db.execute(
            "SELECT ef_search FROM pgvector_search_settings WHERE owner_id = ? AND scope = ?",
            (config.user_id, _scope(config)),
        ).fetchone()
        return int(row[0]) if row else None


def set_ef_search(config: VectorStoreConfig, value: int) -> None:
    """Commit one override, or restore the configured baseline by removing it."""
    key = (config.user_id, _scope(config))
    with closing(_connect(config.user_id)) as db, db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS pgvector_search_settings (
                owner_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                ef_search INTEGER NOT NULL CHECK (ef_search BETWEEN 1 AND 1000),
                PRIMARY KEY (owner_id, scope)
            )
            """
        )
        if value == int(config.connection_params.get("hnsw_ef_search", 64)):
            db.execute("DELETE FROM pgvector_search_settings WHERE owner_id = ? AND scope = ?", key)
        else:
            db.execute(
                """
                INSERT INTO pgvector_search_settings(owner_id, scope, ef_search) VALUES (?, ?, ?)
                ON CONFLICT(owner_id, scope) DO UPDATE SET ef_search = excluded.ef_search
                """,
                (*key, value),
            )
