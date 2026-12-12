"""Bounded metadata-only settlement in an existing native Chroma catalog."""

from __future__ import annotations

import ast
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing

from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import FileIdentitySQLiteConnection
from tldw_Server_API.app.core.DB_Management.chroma_existing_state import (
    ExistingSnapshot,
    require_no_chroma_sidecars,
    validate_existing_chroma_schema,
)
from tldw_Server_API.app.core.DB_Management.chroma_read_validation import (
    ReadBudget,
    existing_sqlite,
    invalid,
    resource_limit,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.hydration_media_cleanup import (
    _CHAT_METADATA_FIELDS,
    _provenance_digest,
)

REMOVE = object()
_UNCHANGED = object()
_LIVE_FIELDS = """
SELECT 'embedding_metadata', rowid, key, string_value, int_value, float_value, bool_value
FROM embedding_metadata WHERE key <> 'chroma:document'
UNION ALL
SELECT 'embedding_metadata_array', rowid, key, string_value, int_value, float_value, bool_value
FROM embedding_metadata_array
UNION ALL
SELECT 'collection_metadata', rowid, key, str_value, int_value, float_value, bool_value
FROM collection_metadata
UNION ALL
SELECT 'segment_metadata', rowid, key, str_value, int_value, float_value, bool_value
FROM segment_metadata
"""

# Table names come exclusively from the fixed scan above.
_EMBEDDING_TABLES = frozenset({"embedding_metadata", "embedding_metadata_array"})
_LIVE_TABLES = _EMBEDDING_TABLES | {"collection_metadata", "segment_metadata"}


def _unique_mapping(pairs: list[tuple[str, object]]) -> dict[str, object]:
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise invalid()
    return mapping


def _decode_literal(raw: str) -> object:
    tree = ast.parse(raw.lstrip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [key.value for key in node.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)]
            if len(keys) != len(node.keys) or len(keys) != len(set(keys)):
                raise invalid()
    return ast.literal_eval(tree)


def rewrite_provenance_value(key: str, value: object, provenance: set[str]) -> object:
    """Return the same value when unchanged, a replacement, or a removal marker."""
    if type(value) in (str, int, float, bool) and key in _CHAT_METADATA_FIELDS:
        if _provenance_digest(key, str(value)) in provenance:
            return REMOVE
    if isinstance(value, dict):
        cleaned = {}
        for name, item in value.items():
            updated = rewrite_provenance_value(name, item, provenance)
            if updated is not REMOVE:
                cleaned[name] = updated
        return value if cleaned == value else cleaned
    if isinstance(value, (tuple, list)):
        cleaned = [updated for item in value if (updated := rewrite_provenance_value(key, item, provenance)) is not REMOVE]
        if isinstance(value, tuple):
            cleaned = tuple(cleaned)
        if not cleaned and value:
            return REMOVE
        return value if cleaned == value else cleaned
    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[", "(")):
        return value
    encode = _encode_json
    try:
        decoded = json.loads(value, object_pairs_hook=_unique_mapping)
    except json.JSONDecodeError:
        # ChromaDB_Library stringifies metadata dictionaries written under extra.
        try:
            decoded = _decode_literal(value)
        except (SyntaxError, ValueError, TypeError) as exc:
            if any(field in value for field in _CHAT_METADATA_FIELDS):
                raise invalid() from exc
            return value
        encode = repr
    cleaned = rewrite_provenance_value(key, decoded, provenance)
    if cleaned is decoded or cleaned == decoded:
        return value
    return REMOVE if cleaned is REMOVE else encode(cleaned)


def _encode_json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise invalid() from exc


def _qualified_edit(key: str, value: object, provenance: set[str], *, embedding: bool) -> object:
    cleaned = rewrite_provenance_value(key, value, provenance)
    if cleaned is not value and key not in _CHAT_METADATA_FIELDS and (not embedding or key != "extra"):
        raise invalid()
    return cleaned


def _typed_edit(key: str, fields: tuple, provenance: set[str], *, embedding: bool) -> object:
    """Examine every populated type and refuse edits to ambiguous catalog rows."""
    text, integer, real, boolean = fields
    values = (text, integer, real, bool(boolean) if boolean is not None else None)
    edits = []
    for column, value in enumerate(values):
        cleaned = _qualified_edit(key, value, provenance, embedding=embedding)
        if cleaned is not value:
            edits.append((column, cleaned))
    if not edits:
        return _UNCHANGED
    if len(edits) != 1 or sum(value is not None for value in fields) != 1:
        raise invalid()
    column, cleaned = edits[0]
    if type(fields[column]) is not (str, int, float, int)[column] or boolean not in (None, 0, 1):
        raise invalid()
    if cleaned is not REMOVE and (not isinstance(cleaned, str) or text is None):
        raise invalid()
    return cleaned


def projected_media_metadata(rows: list[tuple], provenance: set[str]) -> list[tuple]:
    """Predict the live metadata projection using the catalog writer's edit rules."""
    result = []
    for row in rows:
        cleaned = _typed_edit(row[1], row[2:6], provenance, embedding=True)
        if cleaned is _UNCHANGED:
            result.append(row)
        elif cleaned is not REMOVE:
            result.append((*row[:2], cleaned, *row[3:]))
    return sorted(result, key=lambda row: tuple(
        (row[i] is not None, row[i]) for i in (0, 1, 6, 2, 3, 4, 5)
    ))


def _live_edits(db: sqlite3.Connection, budget: ReadBudget, provenance: set[str]) -> Iterator[tuple[str, int, object]]:
    for table, row_id, key, *fields in budget.rows(db, _LIVE_FIELDS, budget.limits.elements):
        cleaned = _typed_edit(key, tuple(fields), provenance, embedding=table in _EMBEDDING_TABLES)
        if cleaned is not _UNCHANGED:
            yield table, row_id, cleaned


def _rewrite_live_fields(db: sqlite3.Connection, budget: ReadBudget, provenance: set[str]) -> None:
    for table, row_id, cleaned in _live_edits(db, budget, provenance):
        if table not in _LIVE_TABLES:
            raise invalid()
        if cleaned is REMOVE:
            updated = db.execute(f"DELETE FROM {table} WHERE rowid=?", (row_id,))  # nosec B608
        elif table in _EMBEDDING_TABLES and isinstance(cleaned, str):
            updated = db.execute(  # nosec B608
                f"UPDATE {table} SET string_value=? WHERE rowid=?", (cleaned, row_id),
            )
        else:
            raise invalid()
        if updated.rowcount != 1:
            raise invalid()


def _queue_edits(db: sqlite3.Connection, budget: ReadBudget, provenance: set[str]) -> Iterator[tuple[int, str, object]]:
    rows = budget.rows(
        db,
        """SELECT entry.seq_id, field.key, field.value, field.type
           FROM embeddings_queue entry, json_each(entry.metadata) field
           WHERE field.type IN ('text','object','array','integer','real','true','false')
             AND field.key <> 'chroma:document'""",
        budget.limits.elements,
    )
    for sequence, key, raw, kind in rows:
        if kind in ("object", "array"):
            original = _decode_queue_metadata(raw)
        elif kind in ("true", "false"):
            original = kind == "true"
        else:
            original = raw
        cleaned = _qualified_edit(key, original, provenance, embedding=True)
        if cleaned is not original:
            yield sequence, key, cleaned


def _decode_queue_metadata(raw: str) -> object:
    try:
        return json.loads(raw, object_pairs_hook=_unique_mapping)
    except (ValueError, TypeError) as exc:
        raise invalid() from exc


def _rewrite_queue_fields(db: sqlite3.Connection, budget: ReadBudget, provenance: set[str]) -> None:
    changed: dict[int, dict[str, object]] = {}
    for sequence, key, cleaned in _queue_edits(db, budget, provenance):
        # Removing a key from the operation resurrects older metadata on replay.
        changed.setdefault(sequence, {})[key] = None if cleaned is REMOVE else cleaned
    for sequence, fields in changed.items():
        [(raw,)] = budget.rows(db, "SELECT metadata FROM embeddings_queue WHERE seq_id=?", 1, (sequence,))
        payload = _decode_queue_metadata(raw)
        if not isinstance(payload, dict) or not fields.keys() <= payload.keys():
            raise invalid()
        payload.update(fields)
        if db.execute(
            "UPDATE embeddings_queue SET metadata=? WHERE seq_id=? AND metadata=?",
            (_encode_json(payload), sequence, raw),
        ).rowcount != 1:
            raise invalid()


def has_chroma_hydration_provenance(snapshot: ExistingSnapshot, provenance: set[str]) -> bool:
    """Verify both metadata representations through the writer's exact matcher."""
    if not provenance:
        return False
    budget = snapshot.budget
    with existing_sqlite(snapshot.path, budget) as db:
        return any(_live_edits(db, budget, provenance)) or any(_queue_edits(db, budget, provenance))


def settle_chroma_hydration_metadata(
    snapshot: ExistingSnapshot, provenance: set[str], *, recheck: Callable[[], None],
) -> None:
    """Rewrite both representations atomically inside an exclusive, SDK-free session."""
    path = snapshot.path
    require_no_chroma_sidecars(path)
    budget = ReadBudget(snapshot.budget.limits)
    catalog = path / "chroma.sqlite3"
    try:
        with closing(sqlite3.connect(
            catalog.as_uri() + "?mode=rw", uri=True, timeout=1, factory=FileIdentitySQLiteConnection,
        )) as db:
            if (
                getattr(db, "file_identity", None) != snapshot.identity[-2:]
                or db.execute("PRAGMA database_list").fetchone() != (0, "main", str(catalog))
            ):
                raise invalid()
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, budget.limits.catalog_bytes)
            db.set_progress_handler(budget.progress, 1)
            if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise invalid()
            if db.execute("PRAGMA secure_delete=ON").fetchone() != (1,):
                raise invalid()
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("PRAGMA trusted_schema=OFF")
            with db:
                db.execute("BEGIN IMMEDIATE")
                recheck()
                validate_existing_chroma_schema(db, budget)
                _rewrite_live_fields(db, budget, provenance)
                _rewrite_queue_fields(db, budget, provenance)
                recheck()
    except sqlite3.Error as exc:
        if budget.sql_exhausted or getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_TOOBIG:
            raise resource_limit() from exc
        raise invalid() from exc
    require_no_chroma_sidecars(path)
