"""Selection and blob joins for Sync restore attachment completeness."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Sync_Contracts.models import SyncEnvelope
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError

from .backends.base import BackendType

if TYPE_CHECKING:
    from .Sync_DB import SyncDatabase


# Match str.strip(), also used by the v1 attachment metadata decoder.
_STRIP_CHARS = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


_INVALID_PG_TEXT = re.compile(r"[\x00\ud800-\udfff]")


def ensure_restore_attachment_parser(db: SyncDatabase, *, connection: Any) -> str | None:
    """Prepare a safe JSON cast for historical TEXT rows, including on PostgreSQL 13–15."""
    native_check = db.execute(
        "SELECT to_regprocedure('pg_catalog.pg_input_is_valid(text,text)') IS NOT NULL AS supported",
        connection=connection,
    ).rows[0]["supported"]
    if native_check:
        return None
    return _install_legacy_attachment_parser(db, connection=connection)


def _install_legacy_attachment_parser(db: SyncDatabase, *, connection: Any) -> str:
    """Return the schema-qualified safe parser on releases without pg_input_is_valid."""
    row = db.execute(
        """
        SELECT pg_catalog.quote_ident(n.nspname) AS schema_name,
               EXISTS (SELECT 1 FROM pg_catalog.pg_proc p
                        WHERE p.pronamespace = n.oid AND p.proname = 'sync_restore_attachment_json'
                          AND p.pronargs = 1 AND p.proargtypes[0] = 'text'::regtype) AS installed
          FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
         WHERE c.oid = 'sync_envelopes'::regclass
        """,
        connection=connection,
    ).rows[0]
    qualified_name: str = row["schema_name"] + ".sync_restore_attachment_json"
    if not row["installed"]:
        # Schema bootstrap holds the same advisory transaction lock as table creation.
        db.execute(
            f"""
            CREATE FUNCTION {qualified_name}(raw text) RETURNS jsonb
            LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE SECURITY INVOKER SET search_path = pg_catalog
            AS $body$
            BEGIN
                RETURN raw::jsonb;
            EXCEPTION WHEN data_exception THEN
                RETURN NULL;
            END
            $body$
            """,  # nosec B608 - catalog-quoted schema and fixed function name.
            connection=connection,
        )
    return qualified_name


def resolve_restore_attachment_parser(db: SyncDatabase, *, connection: Any = None) -> str | None:
    """Read-only lookup for the safe PostgreSQL JSONB parser when initialize=False."""
    if getattr(db, "_restore_attachment_parser_checked", False):
        return getattr(db, "_restore_attachment_parser_sql", None)
    native_check = db.execute(
        "SELECT to_regprocedure('pg_catalog.pg_input_is_valid(text,text)') IS NOT NULL AS supported",
        connection=connection,
    ).rows[0]["supported"]
    if native_check:
        db._restore_attachment_parser_sql = None
        db._restore_attachment_parser_checked = True
        return None
    row = db.execute(
        """
        SELECT pg_catalog.quote_ident(n.nspname) AS schema_name,
               EXISTS (SELECT 1 FROM pg_catalog.pg_proc p
                        WHERE p.pronamespace = n.oid AND p.proname = 'sync_restore_attachment_json'
                          AND p.pronargs = 1 AND p.proargtypes[0] = 'text'::regtype) AS installed
          FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
         WHERE c.oid = 'sync_envelopes'::regclass
        """,
        connection=connection,
    ).rows[0]
    if not row["installed"]:
        raise SyncStoreError("sync_restore_attachment_parser_missing")
    qualified_name: str = row["schema_name"] + ".sync_restore_attachment_json"
    db._restore_attachment_parser_sql = qualified_name
    db._restore_attachment_parser_checked = True
    return qualified_name


def list_restore_attachment_heads(
    db: SyncDatabase,
    dataset_id: str,
    adapter_versions: Sequence[int],
    selected_object_ids: set[str],
    selected_attachment_ids: set[str],
    *,
    max_cursor: int | None = None,
    connection: Any = None,
) -> list[SyncEnvelope]:
    """Select live attachment metadata candidates for final validation by the restore adapter."""
    from .Sync_DB import _envelope_from_row

    if not adapter_versions:
        return []
    # Selection must follow latest-by-object even for a superseded, malformed, or
    # tombstoned latest row. An older matching parent or digest is no longer live.
    params: list[Any] = [dataset_id, *adapter_versions]
    placeholders = ", ".join("?" for _ in adapter_versions)
    cursor_sql = ""
    if max_cursor is not None:
        cursor_sql = " AND server_sequence <= ?"
        params.append(int(max_cursor))
    # A historical nullable deleted flag decodes as false. SQLite can also carry old text flags.
    if db.backend_type == BackendType.POSTGRESQL:
        live_flag = "NOT COALESCE(e.deleted, FALSE)"
    else:
        live_flag = (
            "CASE typeof(e.deleted) WHEN 'integer' THEN e.deleted=0 "
            "ELSE COALESCE(lower(trim(e.deleted)), '') NOT IN ('true','t','1','yes','y') END"
        )
    heads = f"""
        WITH heads AS (
            SELECT MAX(server_sequence) AS seq FROM sync_envelopes
             WHERE dataset_id=? AND domain='attachment.ref' AND status='accepted'
               AND server_sequence>0 AND adapter_version IN ({placeholders}){cursor_sql}
             GROUP BY entity_id
        ), live AS (
            SELECT e.server_sequence,e.adapter_version,e.payload_json,e.payload_clear_json
              FROM heads JOIN sync_envelopes e ON e.server_sequence=heads.seq
             WHERE {live_flag} AND e.operation <> 'tombstone'
        )
    """  # nosec B608 - only parameter placeholders are formatted.
    scope = selected_attachment_ids or selected_object_ids
    if scope:
        postgres = db.backend_type == BackendType.POSTGRESQL
        if postgres:
            # PostgreSQL TEXT cannot represent NUL or an unpaired surrogate. Such IDs may
            # occur inside legacy JSON text; the uncertain-row branch below retains them.
            scope = {key for key in scope if not _INVALID_PG_TEXT.search(key)}
            parse = resolve_restore_attachment_parser(db, connection=connection)
            if parse is None:
                # In PG16+ invalid historical TEXT can be ignored without installing a function.
                docs = (
                    "CASE WHEN pg_catalog.pg_input_is_valid(payload_json,'jsonb') THEN payload_json::jsonb END AS primary_doc, "
                    "CASE WHEN pg_catalog.pg_input_is_valid(payload_clear_json,'jsonb') THEN payload_clear_json::jsonb END AS clear_doc"
                )
            else:
                docs = f"{parse}(payload_json) AS primary_doc, {parse}(payload_clear_json) AS clear_doc"
            empty = """primary_doc IN ('{}'::jsonb,'[]'::jsonb,'null'::jsonb,'false'::jsonb,'0'::jsonb,'""'::jsonb)"""
            wanted = "SELECT jsonb_array_elements_text(CAST(? AS jsonb))"
            fields: tuple[str, ...] = "doc->>'attachment_id'", "doc->>'payload_hash'", "doc->>'blob_hash'", "doc->>'parent_object_id'"
            trim = "btrim"
        else:
            docs = (
                "CASE WHEN json_valid(payload_json) THEN json(payload_json) END AS primary_doc, "
                "CASE WHEN json_valid(payload_clear_json) THEN json(payload_clear_json) END AS clear_doc"
            )
            empty = (
                """primary_doc IN ('{}','[]','null','false','""') OR """
                "(json_type(primary_doc) IN ('integer','real') AND json_extract(primary_doc,'$')=0)"
            )
            wanted = "SELECT value FROM json_each(?)"
            # json_extract uses the first repeated key. Python's json.loads uses the last.
            fields = tuple(
                f"(SELECT value FROM json_each(doc) WHERE key='{key}' ORDER BY id DESC LIMIT 1)"  # nosec B608
                for key in (
                    "attachment_id",
                    "payload_hash",
                    "blob_hash",
                    "parent_object_id",
                )
            )
            trim = "trim"
        # A Python-decodable legacy document may contain an escaped NUL, surrogate
        # or a numeric value outside JSONB's range. Return these rare candidates
        # for the adapter's normal validation, without parsing their bodies in SQL.
        uncertain = (
            """((primary_doc IS NULL AND left(ltrim(payload_json, E' \\t\\n\\r'),1)='{')
                  OR (clear_doc IS NULL AND left(ltrim(payload_clear_json, E' \\t\\n\\r'),1)='{'))"""
            if postgres
            else "FALSE"
        )
        attachment, legacy_hash, blob_hash, parent = fields
        if selected_attachment_ids:
            expected_hash = f"CASE adapter_version WHEN 2 THEN {blob_hash} ELSE {legacy_hash} END"
            # The expressions below are selected solely from the fixed backend projections above.
            predicate = (
                f"{trim}({attachment},?) IN (SELECT id FROM wanted) OR "  # nosec B608
                f"{trim}({expected_hash},?) IN (SELECT id FROM wanted)"  # nosec B608
            )
            trim_params = [_STRIP_CHARS, _STRIP_CHARS]
        else:
            predicate = f"{trim}({parent},?) IN (SELECT id FROM wanted)"  # nosec B608
            trim_params = [_STRIP_CHARS]
        heads += f""", wanted(id) AS ({wanted}),
            docs AS (SELECT server_sequence, adapter_version, payload_json, payload_clear_json, {docs} FROM live),
            metadata AS (SELECT server_sequence, adapter_version, {uncertain} AS uncertain,
                        CASE WHEN primary_doc IS NULL OR {empty} THEN clear_doc ELSE primary_doc END AS doc
                          FROM docs),
            matches AS (SELECT server_sequence FROM metadata WHERE uncertain OR {predicate})
        """  # nosec B608 - fixed projections and catalog-quoted parser. Selection is bound.
        source = "matches"
        params.extend([json.dumps(sorted(scope)), *trim_params])
    else:
        source = "live"
    # Restore consumes the decoded metadata and cursor, never device state, ciphertext or routing data.
    heads += f"""
        SELECT e.server_sequence,e.dataset_id,e.domain,e.entity_id,e.operation,e.client_envelope_id,e.status,
               e.apply_status,e.adapter_version,e.object_revision,e.payload_json,e.payload_clear_json,e.payload_hash,e.deleted
          FROM {source} JOIN sync_envelopes e USING (server_sequence) ORDER BY e.server_sequence
    """  # nosec B608
    return [_envelope_from_row(row) for row in db.execute(heads, tuple(params), connection=connection).rows]


def restore_attachment_statuses(
    db: SyncDatabase,
    dataset_id: str,
    *,
    dataset_owner: str,
    blob_owner: str | None,
    requests: Iterable[tuple[str, str, int | None]],
    connection: Any = None,
) -> dict[tuple[str, str, int | None], str]:
    """Resolve legacy aliases and revision-bound v2 statuses in one scoped join."""
    keys = list(dict.fromkeys(requests))
    if not keys:
        return {}
    if db.backend_type == BackendType.POSTGRESQL:
        wanted = "SELECT value->>0,value->>1,CAST(value->>2 AS bigint) FROM jsonb_array_elements(CAST(? AS jsonb))"
    else:
        wanted = (
            "SELECT json_extract(value,'$[0]'),json_extract(value,'$[1]'),json_extract(value,'$[2]') FROM json_each(?)"
        )
    sql = f"""
        WITH wanted(attachment_id,hash,revision) AS ({wanted}),
        scope AS (SELECT CAST(? AS TEXT) AS dataset_id,CAST(? AS TEXT) AS owner),
        v1_candidates AS (
            SELECT w.attachment_id,w.hash,w.revision,
                   (SELECT u.blob_id
                      FROM sync_blob_upload_sessions u
                     WHERE u.dataset_id=s.dataset_id AND u.attachment_id=w.attachment_id
                       AND u.status='complete' AND u.domain IN ('chat.message','media.item')
                       AND (s.owner IS NULL OR u.owner_user_id=s.owner)
                     ORDER BY u.updated_at DESC, u.upload_id DESC
                     LIMIT 1) AS logical_blob_id,
                   CASE WHEN EXISTS (
                       SELECT 1 FROM sync_blob_upload_sessions u
                        WHERE u.dataset_id=s.dataset_id AND u.attachment_id=w.attachment_id
                          AND u.status='complete' AND u.domain IN ('chat.message','media.item')
                          AND (s.owner IS NULL OR u.owner_user_id=s.owner)
                   ) THEN 1 ELSE 0 END AS has_complete_session
              FROM wanted w CROSS JOIN scope s
             WHERE w.revision IS NULL
               AND NOT EXISTS (
                   SELECT 1 FROM sync_notes_purge_attachment_ids p
                    WHERE p.dataset_id=s.dataset_id AND p.attachment_id=w.attachment_id
               )
        )
        SELECT w.attachment_id,w.hash,w.revision,b.status
          FROM v1_candidates w CROSS JOIN scope s JOIN sync_blob_objects b
            ON b.dataset_id=s.dataset_id AND b.payload_hash=w.hash AND b.status='available'
           AND b.deleted_at IS NULL
           AND (s.owner IS NULL OR b.owner_user_id=s.owner)
         WHERE (w.has_complete_session = 1 AND w.logical_blob_id IS NOT NULL AND b.blob_id=w.logical_blob_id)
            OR (w.has_complete_session = 0 AND (
                b.attachment_id=w.attachment_id OR EXISTS (
                    SELECT 1 FROM sync_attachments a WHERE a.dataset_id=s.dataset_id AND a.attachment_id=w.attachment_id
                                                       AND a.payload_hash=w.hash
                )
            ))
        UNION ALL
        SELECT w.attachment_id,w.hash,w.revision,b.status
          FROM wanted w CROSS JOIN scope s JOIN sync_attachment_revision_bindings r
            ON r.dataset_id=s.dataset_id AND r.attachment_id=w.attachment_id AND r.attachment_revision=w.revision
          JOIN sync_blob_objects b ON b.dataset_id=s.dataset_id AND b.blob_id=r.resolved_blob_id
           AND b.payload_hash=r.blob_hash AND b.size_bytes=r.size_bytes
           AND (b.deleted_at IS NULL OR b.status <> 'available')
           AND (s.owner IS NULL OR b.owner_user_id=s.owner)
    """  # nosec B608 - fixed native JSON table expression, all application values are bound.
    with db.backend.transaction(connection) as conn:
        if any(revision is not None for _, _, revision in keys):
            db._require_attachment_binding_dataset_owner(dataset_id, dataset_owner, connection=conn)
        else:
            db._require_dataset(dataset_id, connection=conn)
        if db.backend_type == BackendType.POSTGRESQL:
            keys = [key for key in keys if not any(_INVALID_PG_TEXT.search(value) for value in key[:2])]
        rows = db.execute(
            sql,
            (json.dumps(keys), dataset_id, blob_owner),
            connection=conn,
        ).rows
    return {(row["attachment_id"], row["hash"], row["revision"]): row["status"] for row in rows}
