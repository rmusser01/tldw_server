"""Indexed lookup of pending primary Watchlists outputs, with read-only discovery of pre-index storage."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends.base import BackendType, DatabaseBackend

INDEX_NAME = "idx_outputs_watchlist_enrichment_pending"
_SQLITE_PREDICATE = """CASE WHEN json_valid(metadata_json) THEN
    json_extract(metadata_json, '$.origin') = 'watchlists'
    AND json_extract(metadata_json, '$.enrichment_status') = 'pending'
    AND coalesce(json_type(metadata_json, '$.variant_of'), 'null') = 'null'
    AND (json_type(metadata_json, '$._enrichment_summary_config') = 'object'
         OR json_type(metadata_json, '$._enrichment_grouping_config') = 'object')
    ELSE 0 END"""
_POSTGRES_PREDICATE = "public.watchlist_output_enrichment_pending(metadata_json)"
_POSTGRES_FUNCTION = """
CREATE OR REPLACE FUNCTION public.watchlist_output_enrichment_pending(raw_metadata text) RETURNS boolean
LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog AS $$
DECLARE meta jsonb;
BEGIN
    meta := raw_metadata::jsonb;
    RETURN meta->>'origin' = 'watchlists' AND meta->>'enrichment_status' = 'pending'
        AND coalesce(meta->'variant_of', 'null'::jsonb) = 'null'::jsonb
        AND (jsonb_typeof(meta->'_enrichment_summary_config') = 'object'
             OR jsonb_typeof(meta->'_enrichment_grouping_config') = 'object');
EXCEPTION WHEN data_exception THEN
    RETURN false;
END;
$$
"""
_PAGE_SIZE = 100


def pending_query(postgres: bool) -> str:
    """Use the identical partial predicate for index maintenance and keyset lookup."""
    predicate = _POSTGRES_PREDICATE if postgres else _SQLITE_PREDICATE
    source = "outputs" if postgres else f"outputs INDEXED BY {INDEX_NAME}"
    return f"SELECT id FROM {source} WHERE user_id = ? AND id > ? AND NOT deleted AND {predicate} ORDER BY id LIMIT ?"  # nosec B608


def ensure_pending_index(backend: DatabaseBackend) -> None:
    """Upgrade the Collections catalog under its schema owner. Existing output metadata stays intact."""
    postgres = backend.backend_type == BackendType.POSTGRESQL
    if postgres:
        if backend.execute("SELECT to_regclass('public.idx_outputs_watchlist_enrichment_pending') AS idx").rows[0]["idx"]:
            return
    elif backend.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (INDEX_NAME,)).first:
        return
    predicate = _POSTGRES_PREDICATE if postgres else _SQLITE_PREDICATE
    with backend.transaction() as conn:
        if postgres:
            backend.execute("LOCK TABLE public.outputs IN SHARE ROW EXCLUSIVE MODE", connection=conn)
            if backend.execute(
                "SELECT to_regclass('public.idx_outputs_watchlist_enrichment_pending') AS idx", connection=conn
            ).rows[0]["idx"]:
                return
            backend.execute(_POSTGRES_FUNCTION, connection=conn)
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {INDEX_NAME} ON outputs(user_id, id) WHERE NOT deleted AND {predicate}",
            connection=conn,
        )


@dataclass
class PendingPage:
    pending: list[int]
    legacy_cursor: int | None = None


_Read = Callable[[str, tuple[Any, ...]], Sequence[Mapping[str, Any]]]


def _read_page(
    read: _Read, *, postgres: bool, has_outputs: bool, has_index: bool, owner: int, after: int, legacy_after: int,
) -> PendingPage:
    if not has_outputs:
        return PendingPage([])
    if has_index:
        rows = read(pending_query(postgres), (str(owner), after, _PAGE_SIZE))
        return PendingPage([int(row["id"]) for row in rows])
    # An untouched historical store receives at most one page of read-only inspection per pass.
    # The first real pending request opens its owner's normal Collections migration path.
    rows = read(
        "SELECT id, CASE WHEN NOT deleted THEN metadata_json END AS metadata_json "
        "FROM outputs WHERE user_id = ? AND id > ? ORDER BY id LIMIT ?",
        (str(owner), legacy_after, _PAGE_SIZE),
    )
    pending = []
    for row in rows:
        if row["metadata_json"] is None:
            continue
        try:
            meta = json.loads(row["metadata_json"])
        except (TypeError, ValueError, RecursionError):
            continue
        if (
            isinstance(meta, dict)
            and meta.get("origin") == "watchlists"
            and meta.get("enrichment_status") == "pending"
            and meta.get("variant_of") is None
            and (isinstance(meta.get("_enrichment_summary_config"), dict)
                 or isinstance(meta.get("_enrichment_grouping_config"), dict))
        ):
            pending.append(int(row["id"]))
    return PendingPage(pending, int(rows[-1]["id"]) if rows else legacy_after)


def inspect_sqlite_page(path: Path, owner: int, after: int, legacy_after: int) -> PendingPage:
    """Probe an existing file without migrations, owner seeding, WAL configuration or file creation."""
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('outputs', ?)", (INDEX_NAME,),
        )}
        return _read_page(
            lambda sql, args: conn.execute(sql, args).fetchall(),
            postgres=False, has_outputs="outputs" in names, has_index=INDEX_NAME in names,
            owner=owner, after=after, legacy_after=legacy_after,
        )


def inspect_postgres_page(backend: DatabaseBackend, owner: int, after: int, legacy_after: int) -> PendingPage:
    """Read the tenant's existing rows with the caller's PostgreSQL scope."""
    row = backend.execute(
        "SELECT to_regclass('public.outputs') AS outputs, to_regclass('public.idx_outputs_watchlist_enrichment_pending') AS idx"
    ).rows[0]
    return _read_page(
        lambda sql, args: backend.execute(sql, args).rows,
        postgres=True, has_outputs=bool(row["outputs"]), has_index=bool(row["idx"]),
        owner=owner, after=after, legacy_after=legacy_after,
    )
