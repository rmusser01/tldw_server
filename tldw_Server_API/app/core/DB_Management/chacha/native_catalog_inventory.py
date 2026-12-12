"""Read the native Chat catalogs in a bounded, owned storage inventory snapshot."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import stat
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.sqlite_policy import _sqlite_readonly_uri
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeCatalogDescriptor

from .native_catalog_convergence import qualify_chat_catalogs
from .native_erasure_schema import NATIVE_ERASURE_TABLES, native_erasure_schema_statements
from .native_erasure_types import ErasedAssetIdentity
from .native_fork_schema import NATIVE_CHAT_TABLES, native_fork_schema_statements
from .native_ownership_schema import NATIVE_OWNERSHIP_TABLES, native_ownership_schema_statements
from .native_ownership_types import NativeAdmission
from .native_storage_schema import (
    NATIVE_STORAGE_TABLES,
    _configured_inventory_roles,
    _require_native_owner_policy,
    native_storage_schema_statements,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeScopeV1

_UNPROVEN = "native_authority_inventory_unproven"
_MAX_ROWS = 10_000
_MAX_SCHEMAS = 1_024
_MAX_OPERATION_JSON = 16 * 1024 * 1024
_MAX_INLINE_BYTES = 20 * 1024 * 1024
_MAX_SECONDS = 5
_HISTORICAL = frozenset(NATIVE_CHAT_TABLES)
_CURRENT = _HISTORICAL | frozenset((*NATIVE_OWNERSHIP_TABLES, *NATIVE_STORAGE_TABLES, *NATIVE_ERASURE_TABLES))
_FILE_TABLES = frozenset((
    "native_chat_asset_candidates", "native_chat_asset_claims", "native_chat_asset_references",
    "native_chat_quota_intents", "native_chat_transfers", "native_chat_erasure_settlements",
))
_OPERATIONS = "native_chat_operations"
_CANDIDATES = "native_chat_asset_candidates"
_TRANSFERS = "native_chat_transfers"
_INTENTS = "native_chat_quota_intents"
_SETTLEMENTS = "native_chat_erasure_settlements"
_LIFECYCLE = "native_chat_owner_lifecycle"
_WORK = "native_chat_cleanup_work"
_STARTUP = "workspace_chat_startup_receipts"
_OPERATION_TEXT_FIELDS = (
    "client_id", "operation_kind", "operation_id", "owner_key", "scope_type", "workspace_id",
    "source_conversation_id", "child_conversation_id", "request_digest", "projection_version", "state",
    "admission_namespace_id", "canonical_request_json", "result_json",
)
_CHAIN_FIELDS = {
    _CANDIDATES: (
        "client_id", "candidate_id", "operation_kind", "operation_id", "owner_key", "attempt_generation",
        "storage_namespace_id", "upload_id", "expected_hash", "expected_size_bytes", "mime_type",
        "representation", "state", "storage_key",
    ),
    _TRANSFERS: (
        "client_id", "candidate_id", "attempt_generation", "quota_user_id", "quota_user_pool_id",
        "physical_authority_id", "root_generation", "host_id", "storage_namespace_id", "upload_id",
        "storage_key", "quota_reservation_key", "transfer_json", "transfer_digest", "authority_snapshot_json",
        "authority_snapshot_digest", "physical_registration_json", "physical_registration_digest",
        "journal_frame_count", "journal_head_digest", "reserve_ack_json", "prepared_proof_json",
        "removal_proof_json", "release_ack_json", "blocker_code",
    ),
    _INTENTS: ("client_id", "candidate_id", "intent_kind", "owner_key", "size_bytes", "state", "quota_owner_json"),
}
_TERMINAL_FIELDS = (
    *(name if name != "pool_ids" else "pool_ids_json" for name in ErasedAssetIdentity.__dataclass_fields__),
    "closed_epoch", "receipt_version",
)


@dataclass
class CatalogChainBudget:
    """Bound retained chain metadata across the configured catalog scan."""

    remaining: int = _MAX_OPERATION_JSON


@dataclass(frozen=True, slots=True)
class PreparedCatalogChain:
    """Catalog facts that still require original AuthNZ and physical verification."""

    owner_namespace_id: str
    request_digest: str
    scope: NativeScopeV1
    candidate: dict[str, Any]
    transfer: dict[str, Any]
    intent: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TerminalCatalogChain:
    """Redacted settlement facts awaiting exact AuthNZ and physical proof."""

    identity: ErasedAssetIdentity
    closed_epoch: int


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise NativeStorageUnavailable(_UNPROVEN)
    return seconds


def _before_query(conn: Any, deadline: float, *, postgres: bool) -> None:
    seconds = _remaining(deadline)
    if postgres:
        conn.execute("SELECT set_config('statement_timeout',%s,true)", (f"{max(1, int(seconds * 1000))}ms",))
        _remaining(deadline)


def _columns(*, postgres: bool, current: bool) -> dict[str, set[tuple[str, str]]]:
    """Read expected columns from the deployed factories without opening another database."""
    ddl = native_fork_schema_statements(postgres=postgres)
    if current:
        ddl += (
            native_ownership_schema_statements(postgres=postgres)
            + native_storage_schema_statements(postgres=postgres)
            + native_erasure_schema_statements(postgres=postgres)
        )
    columns = {
        match[1]: set(re.findall(r"(?:\(|,)\s*(\w+)\s+(TEXT|INTEGER|BIGINT|BOOLEAN)\b", statement))
        for statement in ddl
        if (match := re.search(r"CREATE TABLE (native_chat_\w+)", statement))
    }
    if current:
        columns[_OPERATIONS].update({("admission_epoch", "INTEGER"), ("admission_namespace_id", "TEXT")})
        columns[_LIFECYCLE].update({("owner_namespace_id", "TEXT"), ("writer_protocol_version", "INTEGER")})
    return columns


def _relation_name(name: str, schema: str | None) -> str:
    if name not in _CURRENT and name not in {"conversations", "messages", "message_images"}:
        raise ValueError(_UNPROVEN)
    if schema is None:
        return f'main."{name}"'
    from psycopg import sql

    return sql.Identifier(schema, name).as_string()


def _inventory_counts(conn: Any, names: set[str], *, schema: str | None, deadline: float) -> dict[str, int]:
    """Fetch only bounded counts for auxiliary and physical-evidence tables."""
    counts = {}
    for name in sorted(names):
        _before_query(conn, deadline, postgres=schema is not None)
        relation = _relation_name(name, schema)
        count = conn.execute(
            f"SELECT COUNT(*) AS n FROM (SELECT 1 FROM {relation} LIMIT {_MAX_ROWS + 1}) AS bounded"  # nosec B608 # Fixed table and quoted schema.
        ).fetchone()["n"]
        if count > _MAX_ROWS:
            raise ValueError(_UNPROVEN)
        counts[name] = count
    return counts


def _owner_matches(conn: Any, schema: str | None, client_id: str, namespace_id: str, *, deadline: float) -> bool:
    lifecycle = _relation_name(_LIFECYCLE, schema)
    marker = "%s" if schema is not None else "?"
    _before_query(conn, deadline, postgres=schema is not None)
    owners = conn.execute(
        f"SELECT owner_namespace_id FROM {lifecycle} WHERE client_id={marker} LIMIT 2",  # nosec B608 # Quoted fixed table and bound value.
        (client_id,),
    ).fetchall()
    return len(owners) == 1 and owners[0]["owner_namespace_id"] == namespace_id


def _inventory_request(row: Any) -> Any | None:
    """Validate the canonical original operation shared by both inventory paths."""
    from tldw_Server_API.app.core.Chat.native_fork_projection import (
        native_asset_retention_request_digest,
        native_fork_request_digest,
    )
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1, NativeForkRequestV1

    from .native_fork_store import NativeForkStore

    try:
        NativeAdmission(row["client_id"], row["admission_epoch"], row["admission_namespace_id"])
        fork = row["operation_kind"] == "native_fork_v1"
        if not fork and row["operation_kind"] != "native_asset_retention_v1":
            return None
        request_type = NativeForkRequestV1 if fork else NativeAssetRetentionRequestV1
        request = request_type.model_validate_json(row["canonical_request_json"])
        request_digest = native_fork_request_digest if fork else native_asset_retention_request_digest
        if (
            (request.operation_id, request.owner_key, request.source_conversation_id)
            != (row["operation_id"], row["owner_key"], row["source_conversation_id"])
            or (request.scope.kind, request.scope.workspace_id) != (row["scope_type"], row["workspace_id"])
            or request_digest(request) != row["request_digest"]
            or request.request_digest != row["request_digest"]
            or row["projection_version"] != "native-fork-v1"
            or row["state"] not in {"preparing", "committed", "rejected", "expired", "gone"}
            or type(row["attempt_generation"]) is not int
            or row["attempt_generation"] < 0
            or execution_json(request.model_dump(mode="json")) != row["canonical_request_json"]
        ):
            return None
        NativeForkStore._result(dict(row))  # Validates existing committed receipts as well.
        return request
    except (ValueError, TypeError, RecursionError):
        return None


def _operation_is_non_file(
    conn: Any, row: Any, *, schema: str | None, inventory_role: str | None, inspect_inline: bool, deadline: float,
) -> bool:
    """Require a valid original request and prove any embedded bytes are held by messages."""
    if row["file_bound"] or (request := _inventory_request(row)) is None:
        return False
    retained = [entry for entry in request.asset_manifest if entry.fidelity_disposition == "retained"]
    if not retained:
        return True
    if row["operation_kind"] != "native_fork_v1" or not inspect_inline or any(
        entry.representation != "embedded_image_v1" or entry.role != "message_image" for entry in retained
    ):
        return False
    if schema is None:
        return _inline_manifest_matches(conn, schema, row, request, retained, deadline=deadline)
    if inventory_role is None or not _owner_matches(
        conn, schema, row["client_id"], row["admission_namespace_id"], deadline=deadline,
    ):
        return False
    with _postgres_inline_owner(conn, schema, inventory_role, row["client_id"], deadline=deadline):
        return _inline_manifest_matches(conn, schema, row, request, retained, deadline=deadline)


def _inline_manifest_matches(
    conn: Any, schema: str | None, row: Any, request: Any, entries: list[Any], *, deadline: float,
) -> bool:
    """Qualify an exact DB-owned message image under the original source scope."""
    from .message_store import MessageStore

    postgres = schema is not None
    conversations = _relation_name("conversations", schema)
    messages = _relation_name("messages", schema)
    images = _relation_name("message_images", schema)
    placeholder = "%s" if postgres else "?"
    workspace_match = "IS NOT DISTINCT FROM" if postgres else "IS"
    only = "ONLY " if postgres else ""
    length = "octet_length" if postgres else "length"
    selected = {item.id for item in request.input.selection.messages}
    for entry in entries:
        _remaining(deadline)
        message_id, _, position = entry.reference_id.rpartition(":")
        if (
            entry.reference_id != entry.asset_id or entry.reference_revision != entry.revision
            or message_id not in selected
            or (position != "primary" and re.fullmatch(r"(0|[1-9][0-9]{0,8})", position) is None)
        ):
            return False
        mime = next((
            kind for kind in ("image/png", "image/jpeg", "image/gif", "image/webp")
            if MessageStore._history_digest([entry.hash, kind]) == entry.revision
        ), None)
        if mime is None:
            return False
        params = (row["client_id"], request.source_conversation_id, message_id, request.scope.kind, request.scope.workspace_id, mime)
        if position == "primary":
            join = ""
            field = "m"
            position_filter = f"AND NOT EXISTS (SELECT 1 FROM {only}{images} i WHERE i.message_id=m.id)"  # nosec B608 # Fixed table and quoted schema.
        else:
            join = f"JOIN {only}{images} i ON i.message_id=m.id"
            field = "i"
            position_filter = f"AND i.position={placeholder}"
            params += (int(position),)
        data = f"{field}.image_data"
        projection = f"encode(sha256({data}), 'hex')" if postgres else data
        query = (
            f"SELECT {projection} AS content, {length}({data}) AS size_bytes FROM {only}{messages} m "  # nosec B608 # Fixed fields and quoted catalog.
            f"JOIN {only}{conversations} c ON c.id=m.conversation_id AND c.client_id=m.client_id {join} "
            f"WHERE m.client_id={placeholder} AND m.conversation_id={placeholder} AND m.id={placeholder} "
            f"AND c.scope_type={placeholder} AND c.workspace_id {workspace_match} {placeholder} "
            f"AND NOT m.deleted AND NOT c.deleted AND {field}.image_mime_type={placeholder} "
            f"AND {length}({data}) BETWEEN 1 AND {_MAX_INLINE_BYTES} {position_filter}"
        )
        _before_query(conn, deadline, postgres=postgres)
        picture = conn.execute(query, params).fetchone()
        if not picture or not 1 <= picture["size_bytes"] <= _MAX_INLINE_BYTES:
            return False
        digest = picture["content"] if postgres else hashlib.sha256(picture["content"]).hexdigest()
        if digest != entry.hash:
            return False
    return True


def _debit_chain_metadata(
    conn: Any, table: str, fields: tuple[str, ...], *, schema: str | None, deadline: float, budget: CatalogChainBudget,
) -> None:
    relation = _relation_name(table, schema)
    length = "octet_length" if schema is not None else "length"
    cast = "TEXT" if schema is not None else "BLOB"
    size = " + ".join(f"COALESCE({length}(CAST({field} AS {cast})),0)" for field in fields)
    _before_query(conn, deadline, postgres=schema is not None)
    consumed = conn.execute(
        f"SELECT COALESCE(SUM({size}),0) AS n FROM {relation}",  # nosec B608 # Fixed fields and quoted relation.
    ).fetchone()["n"]
    if consumed > budget.remaining:
        raise ValueError(_UNPROVEN)
    budget.remaining -= consumed


def _read_chain_rows(
    conn: Any, table: str, count: int, *, schema: str | None, deadline: float, budget: CatalogChainBudget,
) -> dict[tuple[str, str], dict[str, Any]]:
    fields = _CHAIN_FIELDS[table]
    relation = _relation_name(table, schema)
    _debit_chain_metadata(conn, table, fields, schema=schema, deadline=deadline, budget=budget)
    _before_query(conn, deadline, postgres=schema is not None)
    rows = conn.execute(
        f"SELECT {', '.join(fields)} FROM {relation}",  # nosec B608 # Fixed fields and quoted relation.
    ).fetchall()
    keyed = {(row["client_id"], row["candidate_id"]): dict(row) for row in rows}
    if len(rows) != count or len(keyed) != count:
        raise ValueError(_UNPROVEN)
    return keyed


def _prepared_rows(
    conn: Any, counts: dict[str, int], *, schema: str | None, deadline: float, budget: CatalogChainBudget,
) -> dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    count = counts.get(_CANDIDATES, 0)
    if not count or any(counts.get(name) != count for name in (_TRANSFERS, _INTENTS)):
        return {}
    candidates, transfers, intents = (
        _read_chain_rows(conn, name, count, schema=schema, deadline=deadline, budget=budget) for name in _CHAIN_FIELDS
    )
    if candidates.keys() != transfers.keys() or candidates.keys() != intents.keys():
        return {}
    grouped = defaultdict(list)
    for key, candidate in candidates.items():
        _remaining(deadline)
        transfer, intent = transfers[key], intents[key]
        if (
            candidate["state"] != "prepared"
            or candidate["attempt_generation"] != transfer["attempt_generation"]
            or not all(transfer[field] for field in (
                "physical_registration_json", "physical_registration_digest", "reserve_ack_json", "prepared_proof_json",
            ))
            or any(transfer[field] is not None for field in (
                "blocker_code", "journal_frame_count", "journal_head_digest", "removal_proof_json", "release_ack_json",
            ))
            or (intent["intent_kind"], intent["state"], intent["owner_key"], intent["size_bytes"])
            != ("reserve", "confirmed", candidate["owner_key"], candidate["expected_size_bytes"])
        ):
            return {}
        grouped[(candidate["client_id"], candidate["operation_kind"], candidate["operation_id"])].append(
            (candidate, transfer, intent),
        )
    return grouped


def _prepared_operation_chains(
    conn: Any, operation: Any, rows: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    *, schema: str | None, deadline: float,
) -> list[PreparedCatalogChain]:
    if (
        operation["operation_kind"] != "native_asset_retention_v1" or operation["state"] != "preparing"
        or (request := _inventory_request(operation)) is None
        or not _owner_matches(conn, schema, operation["client_id"], operation["admission_namespace_id"], deadline=deadline)
    ):
        return []
    retained = {
        (entry.hash, entry.representation) for entry in request.asset_manifest if entry.fidelity_disposition == "retained"
    }
    return [
        PreparedCatalogChain(
            operation["admission_namespace_id"], operation["request_digest"], request.scope, candidate, transfer, intent,
        )
        for candidate, transfer, intent in rows
        if (candidate["expected_hash"], candidate["representation"]) in retained
        and (candidate["owner_key"], candidate["attempt_generation"])
        == (operation["owner_key"], operation["attempt_generation"])
    ]


def _require_terminal_catalog(conn: Any, schema: str | None, inventory_role: str | None, *, deadline: float) -> None:
    """Prove the deployed deletion, erasure and alias guards before consuming terminal rows."""
    _before_query(conn, deadline, postgres=schema is not None)
    if schema is None:
        qualify_chat_catalogs(conn, postgres=False, require_settlement=True)
        return
    from psycopg import sql

    if inventory_role is None:
        raise ValueError(_UNPROVEN)
    # The structural verifier recognizes policy definitions from the configured
    # login. All owner rows below are read after restoring the inventory role.
    login = conn.info.user
    conn.execute("SET LOCAL ROLE NONE")
    _require_snapshot_scope(conn, login, login, "", deadline=deadline)
    conn.execute(sql.SQL("SET LOCAL search_path TO pg_catalog, {}").format(sql.Identifier(schema)))
    qualify_chat_catalogs(conn, postgres=True, schema=schema, require_settlement=True)
    conn.execute("SET LOCAL search_path TO pg_catalog")
    conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(inventory_role)))
    _require_snapshot_scope(conn, login, inventory_role, "", deadline=deadline)


def _terminal_catalog_chains(
    conn: Any, *, schema: str | None, inventory_role: str | None, deadline: float, budget: CatalogChainBudget,
) -> tuple[list[TerminalCatalogChain], int]:
    """Consume only fully acknowledged rows with verified redaction and no live descriptor."""
    _require_terminal_catalog(conn, schema, inventory_role, deadline=deadline)
    _debit_chain_metadata(conn, _SETTLEMENTS, _TERMINAL_FIELDS, schema=schema, deadline=deadline, budget=budget)
    settlements = _relation_name(_SETTLEMENTS, schema)
    epochs = _relation_name("native_chat_erasure_epochs", schema)
    requests = _relation_name("native_chat_erasure_requests", schema)
    owners = _relation_name(_LIFECYCLE, schema)
    work = _relation_name(_WORK, schema)
    burned = _relation_name("native_chat_erased_keys", schema)
    candidates = _relation_name(_CANDIDATES, schema)
    transfers = _relation_name(_TRANSFERS, schema)
    # The qualified delete guard checks the operation's burn at redaction.
    # Retained burn keys establish owner-level consistency, without an asset link.
    _before_query(conn, deadline, postgres=schema is not None)
    rows = conn.execute(f"""SELECT {', '.join('s.' + field for field in _TERMINAL_FIELDS)},
        (SELECT w.work_id FROM {work} w WHERE w.client_id=s.client_id AND w.owner_namespace_id=s.owner_namespace_id
           AND w.candidate_id=s.candidate_id AND w.attempt_generation=s.attempt_generation
           AND w.kind='candidate_generation' AND w.phase='settle_assets' AND w.state='verified'
           AND length(w.work_id) BETWEEN 1 AND 256) AS verified_work_id
        FROM {settlements} s JOIN {epochs} e ON e.client_id=s.client_id
          AND e.owner_namespace_id=s.owner_namespace_id AND e.closed_epoch=s.closed_epoch
        JOIN {owners} l ON l.client_id=s.client_id AND l.owner_namespace_id=s.owner_namespace_id
        WHERE s.physical_erased AND s.quota_erased AND s.receipt_version='native-erased-v1'
          AND EXISTS (SELECT 1 FROM {requests} r WHERE r.client_id=s.client_id
                     AND r.owner_namespace_id=s.owner_namespace_id AND r.closed_epoch=s.closed_epoch)
          AND EXISTS (SELECT 1 FROM {work} w WHERE w.client_id=s.client_id
                     AND w.owner_namespace_id=s.owner_namespace_id AND w.closed_epoch=s.closed_epoch
                     AND w.kind='epoch_phase' AND w.phase='redact_settled' AND w.state='verified')
          AND ((e.phase IN ('verify','verified') AND l.state='erasing' AND l.admission_epoch=s.closed_epoch)
               OR (e.phase='reopened' AND (l.admission_epoch>s.closed_epoch
                        OR (l.admission_epoch=s.closed_epoch AND l.state='open'))
                   AND EXISTS (SELECT 1 FROM {work} w WHERE w.client_id=s.client_id
                        AND w.owner_namespace_id=s.owner_namespace_id AND w.closed_epoch=s.closed_epoch
                        AND w.kind='epoch_phase' AND w.phase='reopened' AND w.state='verified')
                   AND NOT EXISTS (SELECT 1 FROM {requests} r WHERE r.client_id=s.client_id
                        AND r.owner_namespace_id=s.owner_namespace_id AND r.closed_epoch=s.closed_epoch
                        AND r.acknowledgment_state!='acknowledged')))
          AND EXISTS (SELECT 1 FROM {burned} b WHERE b.client_id=s.client_id
                      AND b.operation_kind='native_asset_retention_v1')
          AND NOT EXISTS (SELECT 1 FROM {candidates} c WHERE c.client_id=s.client_id
                      AND (c.candidate_id=s.candidate_id OR c.storage_namespace_id=s.namespace_id OR c.upload_id=s.upload_id))
          AND NOT EXISTS (SELECT 1 FROM {transfers} t WHERE t.client_id=s.client_id
                      AND (t.candidate_id=s.candidate_id OR t.storage_namespace_id=s.namespace_id OR t.upload_id=s.upload_id))
        ORDER BY s.client_id,s.candidate_id,s.attempt_generation,s.closed_epoch""").fetchall()  # nosec B608 # Fixed fields and quoted catalog.
    chains = []
    verified_work = set()
    for row in rows:
        _remaining(deadline)
        pool_ids = tuple(json.loads(row["pool_ids_json"]))
        if row["pool_ids_json"] != json.dumps(pool_ids, separators=(",", ":")):
            raise ValueError(_UNPROVEN)
        identity = ErasedAssetIdentity(**{
            key: pool_ids if key == "pool_ids" else row[key] for key in ErasedAssetIdentity.__dataclass_fields__
        })
        chains.append(TerminalCatalogChain(identity, row["closed_epoch"]))
        work_id = row["verified_work_id"]
        if type(work_id) is str:
            budget.remaining -= len(work_id.encode("utf-8"))
            if budget.remaining < 0:
                raise ValueError(_UNPROVEN)
            verified_work.add((identity.client_id, work_id))
    return chains, len(verified_work)


def _summarize(
    conn: Any, descriptor: NativeCatalogDescriptor, names: set[str], *, schema: str | None,
    expected_owner: tuple[str, str] | None, deadline: float, budget: CatalogChainBudget, allow_prepared: bool,
    inventory_role: str | None = None,
) -> dict[str, Any]:
    _remaining(deadline)
    postgres = schema is not None
    if names and names not in (_HISTORICAL, _CURRENT):
        raise ValueError(_UNPROVEN)
    if expected_owner is not None:
        if names != _CURRENT:
            raise ValueError(_UNPROVEN)
        NativeAdmission(expected_owner[0], 0, expected_owner[1])
        if not _owner_matches(conn, schema, *expected_owner, deadline=deadline):
            raise ValueError(_UNPROVEN)

    counts = _inventory_counts(conn, names, schema=schema, deadline=deadline)
    unknown = sum(counts.get(name, 0) for name in _FILE_TABLES)
    if counts.get(_WORK):
        work = _relation_name(_WORK, schema)
        _before_query(conn, deadline, postgres=postgres)
        unknown += conn.execute(
            f"SELECT COUNT(*) AS n FROM {work} WHERE kind<>'epoch_phase' OR candidate_id IS NOT NULL"  # nosec B608 # Quoted fixed table.
        ).fetchone()["n"]

    terminal_chains, verified_work = (
        _terminal_catalog_chains(conn, schema=schema, inventory_role=inventory_role, deadline=deadline, budget=budget)
        if counts.get(_SETTLEMENTS) and allow_prepared else ([], 0)
    )
    unknown -= len(terminal_chains) + verified_work
    chains = []
    prepared_operations = 0
    non_file = 0
    prepared = (
        _prepared_rows(conn, counts, schema=schema, deadline=deadline, budget=budget)
        if names == _CURRENT and allow_prepared else {}
    )
    inspect_inline = unknown == 3 * sum(map(len, prepared.values()))
    if names == _CURRENT and counts.get(_OPERATIONS):
        operations = _relation_name(_OPERATIONS, schema)
        candidates = _relation_name("native_chat_asset_candidates", schema)
        length = "octet_length" if postgres else "length"
        fields = _OPERATION_TEXT_FIELDS if postgres else tuple(
            f"CAST({name} AS BLOB)" for name in _OPERATION_TEXT_FIELDS
        )
        total_bytes = " + ".join(f"COALESCE({length}({field}),0)" for field in fields)
        _before_query(conn, deadline, postgres=postgres)
        total = conn.execute(
            f"SELECT COALESCE(SUM({total_bytes}),0) AS n FROM {operations}"  # nosec B608 # Fixed columns and quoted catalog.
        ).fetchone()["n"]
        if total > _MAX_OPERATION_JSON:
            raise ValueError(_UNPROVEN)
        _before_query(conn, deadline, postgres=postgres)
        operations_cursor = conn.execute(
            f"SELECT {', '.join('o.' + field for field in _OPERATION_TEXT_FIELDS)}, o.admission_epoch, o.attempt_generation,"  # nosec B608 # Fixed columns and quoted catalogs.
            f" EXISTS (SELECT 1 FROM {candidates} c WHERE c.client_id=o.client_id "
            "AND c.operation_kind=o.operation_kind AND c.operation_id=o.operation_id) AS file_bound "
            f"FROM {operations} o"
        )
        for _ in range(counts[_OPERATIONS]):
            _remaining(deadline)
            row = operations_cursor.fetchone()
            if row is None:
                raise ValueError(_UNPROVEN)
            _remaining(deadline)
            key = (row["client_id"], row["operation_kind"], row["operation_id"])
            if candidates_for_operation := prepared.get(key):
                verified = _prepared_operation_chains(conn, row, candidates_for_operation, schema=schema, deadline=deadline)
                chains.extend(verified)
                if len(verified) == len(candidates_for_operation):
                    prepared_operations += 1
                continue
            non_file += _operation_is_non_file(
                conn, row, schema=schema, inventory_role=inventory_role,
                inspect_inline=inspect_inline, deadline=deadline,
            )
    unknown += counts.get(_OPERATIONS, 0) - non_file - prepared_operations - 3 * len(chains)
    _remaining(deadline)
    return {
        "descriptor": asdict(descriptor),
        "native_table_counts": counts,
        "unqualified_file_count": unknown,
        "non_file_count": non_file,
        "chains": sorted(chains, key=lambda chain: (chain.candidate["client_id"], chain.candidate["candidate_id"])),
        "terminal_chains": terminal_chains,
    }


def _validate_columns(actual: set[tuple[str, str]], expected: set[tuple[str, str]], name: str) -> None:
    additions = {
        "native_chat_asset_references": {("role", "TEXT")},
        "native_chat_quota_intents": {("quota_owner_json", "TEXT")},
    }
    if actual not in (expected, expected | additions.get(name, set())):
        raise ValueError(_UNPROVEN)


def _sqlite_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        status = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(_UNPROVEN)
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


def _inspect_sqlite_catalog(
    path: Path, descriptor: NativeCatalogDescriptor, *, expected_owner: tuple[str, str] | None = None,
    budget: CatalogChainBudget | None = None, allow_prepared: bool = True,
) -> dict[str, Any]:
    """Own a read-only snapshot of one exact local catalog without applying migrations."""
    deadline = time.monotonic() + _MAX_SECONDS
    try:
        if descriptor.backend != "sqlite" or descriptor.catalog_identity != str(path) or path.resolve(strict=True) != path:
            raise ValueError(_UNPROVEN)
        files = [path, Path(f"{path}-wal"), Path(f"{path}-shm"), Path(f"{path}-journal")]
        before = tuple(map(_sqlite_identity, files))
        if before[0] is None or before[3] is not None or (before[1] is None) != (before[2] is None):
            raise ValueError(_UNPROVEN)
        uri = _sqlite_readonly_uri(path)
        if before[1] is None:
            # In the quiesced, checkpointed case avoid SQLite creating WAL
            # sidecars for a database left in WAL journal mode.
            uri += "&immutable=1"
        with closing(sqlite3.connect(uri, uri=True, timeout=min(1, _remaining(deadline)))) as conn:
            conn.row_factory = sqlite3.Row
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1_000)
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            _remaining(deadline)
            if [row[0] for row in conn.execute("PRAGMA quick_check(1)")] != ["ok"]:
                raise ValueError(_UNPROVEN)
            _remaining(deadline)
            rows = conn.execute(
                "SELECT name,type,sql FROM main.sqlite_master "
                "WHERE substr(lower(name),1,12)='native_chat_' AND type IN ('table','view') LIMIT 129"
            ).fetchall()
            names = {row["name"] for row in rows}
            if len(rows) > 128 or names - _CURRENT or any(
                row["type"] != "table" or not (row["sql"] or "").upper().startswith("CREATE TABLE ") for row in rows
            ):
                raise ValueError(_UNPROVEN)
            if names:
                _remaining(deadline)
                if names == _CURRENT or conn.execute(
                    "SELECT 1 FROM main.sqlite_master WHERE name=? AND type='table'", (_STARTUP,),
                ).fetchone():
                    qualify_chat_catalogs(conn, postgres=False)
                expected = _columns(postgres=False, current=names == _CURRENT)
                for name in names:
                    _remaining(deadline)
                    actual = {(row["name"], row["type"]) for row in conn.execute("SELECT * FROM pragma_table_xinfo(?)", (name,))}
                    _validate_columns(actual, expected[name], name)
            result = _summarize(
                conn, descriptor, names, schema=None, expected_owner=expected_owner, deadline=deadline,
                budget=budget if budget is not None else CatalogChainBudget(), allow_prepared=allow_prepared,
            )
        after = tuple(map(_sqlite_identity, files))
        if before != after:
            raise ValueError(_UNPROVEN)
        _remaining(deadline)
        return result
    except (OSError, ValueError, AttributeError, LookupError, TypeError, sqlite3.Error):
        raise NativeStorageUnavailable(_UNPROVEN) from None


def _inventory_baseline(conn: Any, login: str) -> str:
    row = conn.execute(
        "SELECT current_user::text AS effective, session_user::text AS login, "
        "current_schema() AS schema, current_setting('app.current_user_id', true) AS tenant, "
        "current_setting('app.user_id', true) AS user_id, current_setting('app.org_ids', true) AS org_ids, "
        "current_setting('app.team_ids', true) AS team_ids, current_setting('app.is_admin', true) AS admin, "
        "current_setting('row_security') AS row_security, r.rolsuper, r.rolbypassrls "
        "FROM pg_roles r WHERE r.rolname = session_user"
    ).fetchone()
    if row is None:
        raise ValueError(_UNPROVEN)
    configured_schema = row.pop("schema")
    if not configured_schema or row != {
        "effective": login, "login": login, "tenant": "", "user_id": "", "org_ids": "", "team_ids": "",
        "admin": "0", "row_security": "on", "rolsuper": False, "rolbypassrls": False,
    }:
        raise ValueError(_UNPROVEN)
    return configured_schema


def _require_snapshot_scope(conn: Any, login: str, role: str, tenant: str, *, deadline: float) -> None:
    _before_query(conn, deadline, postgres=True)
    state = conn.execute(
        "SELECT current_user::text AS effective, session_user::text AS login, "
        "current_setting('transaction_read_only') AS readonly, current_setting('transaction_isolation') AS isolation, "
        "current_setting('row_security') AS row_security, current_setting('search_path') AS search_path, "
        "current_setting('app.current_user_id', true) AS tenant, current_setting('app.user_id', true) AS user_id, "
        "current_setting('app.org_ids', true) AS org_ids, current_setting('app.team_ids', true) AS team_ids, "
        "current_setting('app.is_admin', true) AS admin, r.rolsuper, r.rolbypassrls "
        "FROM pg_roles r WHERE r.rolname=current_user"
    ).fetchone()
    if state != {
        "effective": role, "login": login, "readonly": "on", "isolation": "repeatable read", "row_security": "on",
        "search_path": "pg_catalog", "tenant": tenant, "user_id": tenant, "org_ids": "", "team_ids": "", "admin": "0",
        "rolsuper": False, "rolbypassrls": False,
    }:
        raise NativeStorageUnavailable(_UNPROVEN)


def _bind_inline_tenant(conn: Any, client_id: str, *, deadline: float) -> None:
    _before_query(conn, deadline, postgres=True)
    conn.execute(
        "SELECT set_config('app.current_user_id',%s,true), set_config('app.user_id',%s,true)",
        (client_id, client_id),
    )


@contextmanager
def _postgres_inline_owner(
    conn: Any, schema: str, inventory_role: str, client_id: str, *, deadline: float,
) -> Iterator[None]:
    """Use the original checkout's ordinary owner scope only for inline message evidence."""
    from psycopg import sql

    login = conn.info.user
    _before_query(conn, deadline, postgres=True)
    conn.execute("SET LOCAL ROLE NONE")
    _bind_inline_tenant(conn, client_id, deadline=deadline)
    _require_snapshot_scope(conn, login, login, client_id, deadline=deadline)
    _before_query(conn, deadline, postgres=True)
    scope = conn.execute(
        "SELECT row_security_active(%s::regclass) AS conversations, row_security_active(%s::regclass) AS messages",
        (_relation_name("conversations", schema), _relation_name("messages", schema)),
    ).fetchone()
    if scope != {"conversations": True, "messages": True}:
        raise NativeStorageUnavailable(_UNPROVEN)
    # Exceptions abort the caller-owned snapshot, whose rollback clears these local settings.
    yield
    _before_query(conn, deadline, postgres=True)
    conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(inventory_role)))
    _bind_inline_tenant(conn, "", deadline=deadline)
    _require_snapshot_scope(conn, login, inventory_role, "", deadline=deadline)


@contextmanager
def _native_inventory_snapshot(backend: Any, *, inventory_role: str, deadline: float) -> Iterator[tuple[Any, str]]:
    """Return the checkout only after proving that its local role and read settings were cleared."""
    from psycopg import sql
    from psycopg.pq import TransactionStatus

    with scoped_context(user_id=None, org_ids=(), team_ids=(), is_admin=False, session_role=None):
        pool = backend.get_pool()
        conn = pool.get_connection(timeout=_remaining(deadline))
        verified = False
        try:
            login = conn.info.user
            if (
                not login or login == inventory_role or backend._tx_depth(conn)
                or conn.info.transaction_status not in (TransactionStatus.IDLE, TransactionStatus.INTRANS)
            ):
                raise ValueError(_UNPROVEN)
            _remaining(deadline)
            configured_schema = _inventory_baseline(conn, login)
            conn.commit()
            if conn.info.transaction_status != TransactionStatus.IDLE:
                raise ValueError(_UNPROVEN)
            _remaining(deadline)
            conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            _before_query(conn, deadline, postgres=True)
            conn.execute("SET LOCAL lock_timeout = '1000ms'")
            role = conn.execute(
                "SELECT rolcanlogin, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = %s", (inventory_role,),
            ).fetchone()
            if role != {"rolcanlogin": False, "rolsuper": False, "rolbypassrls": False}:
                raise ValueError(_UNPROVEN)
            conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(inventory_role)))
            conn.execute("SET LOCAL row_security = on")
            conn.execute("SET LOCAL search_path = pg_catalog")
            _require_snapshot_scope(conn, login, inventory_role, "", deadline=deadline)
            try:
                yield conn, configured_schema
            finally:
                conn.rollback()
                if time.monotonic() < deadline:
                    if (
                        conn.info.transaction_status != TransactionStatus.IDLE
                        or _inventory_baseline(conn, login) != configured_schema
                    ):
                        raise ValueError(_UNPROVEN)
                    conn.commit()
                    verified = conn.info.transaction_status == TransactionStatus.IDLE
                    if not verified:
                        raise ValueError(_UNPROVEN)
        finally:
            if verified:
                pool.return_connection(conn)
            else:
                pool.invalidate_connection(conn)


def _pg_route_descriptor(conn: Any, schema: str, *, database: str) -> NativeCatalogDescriptor:
    host, port = conn.info.host, conn.info.port
    if (
        type(host) is not str or not host or "," in host or any(ord(c) < 32 for c in host)
        or type(port) is not int or not 0 < port < 65536 or not database or conn.info.dbname != database
    ):
        raise ValueError(_UNPROVEN)
    route = {"version": "native-pg-catalog-route-v1", "host": host, "port": port, "database": database, "schema": schema}
    encoded = json.dumps(route, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return NativeCatalogDescriptor("postgres:sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest(), "postgres", None, None)


def _postgres_schema(conn: Any, schema: str, inventory_role: str, *, deadline: float) -> set[str]:
    _before_query(conn, deadline, postgres=True)
    if not conn.execute(
        "SELECT has_schema_privilege(current_user,%s,'USAGE') AS allowed", (schema,),
    ).fetchone()["allowed"]:
        raise ValueError(_UNPROVEN)
    _before_query(conn, deadline, postgres=True)
    relations = conn.execute(
        "SELECT c.oid,c.relname AS name,c.relkind::text AS kind,c.relpersistence::text AS persistence,"
        "c.relrowsecurity AS rls,c.relforcerowsecurity AS forced,"
        "has_table_privilege(current_user,c.oid,'SELECT') AS readable,"
        "EXISTS (SELECT 1 FROM pg_inherits i WHERE i.inhrelid=c.oid OR i.inhparent=c.oid) AS inherits "
        "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
        "WHERE n.nspname=%s AND left(lower(c.relname),12)='native_chat_' AND c.relkind IN ('r','v','m','f','p') "
        "AND NOT (n.nspname='public' AND c.relname IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')) "
        "LIMIT 129", (schema,),
    ).fetchall()
    names = {row["name"] for row in relations}
    if len(relations) > 128 or names and names not in (_HISTORICAL, _CURRENT):
        raise ValueError(_UNPROVEN)
    expected = _columns(postgres=True, current=names == _CURRENT)
    for relation in relations:
        _remaining(deadline)
        if (
            relation["kind"] != "r" or relation["persistence"] != "p"
            or not relation["rls"] or not relation["forced"] or not relation["readable"] or relation["inherits"]
        ):
            raise ValueError(_UNPROVEN)
        _before_query(conn, deadline, postgres=True)
        _require_native_owner_policy(conn, relation["oid"], relation["name"], inventory_role=inventory_role)
        _before_query(conn, deadline, postgres=True)
        columns = conn.execute(
            "SELECT attname,upper(format_type(atttypid,atttypmod)) AS kind FROM pg_attribute "
            "WHERE attrelid=%s AND attnum>0 AND NOT attisdropped", (relation["oid"],),
        ).fetchall()
        _validate_columns({(row["attname"], row["kind"]) for row in columns}, expected[relation["name"]], relation["name"])
    return names


def _inspect_postgres_catalogs(
    backend: Any, *, inventory_role: str | None = None, expected_owner: tuple[str, str] | None = None,
    budget: CatalogChainBudget | None = None,
) -> list[dict[str, Any]]:
    """Read every bounded configured PostgreSQL schema using the explicit exact inventory role."""
    from psycopg import Error

    if type(inventory_role) is not str or inventory_role not in _configured_inventory_roles():
        raise NativeStorageUnavailable(_UNPROVEN)
    if budget is None:
        budget = CatalogChainBudget()
    try:
        if backend.backend_type != BackendType.POSTGRESQL:
            raise ValueError(_UNPROVEN)
        deadline = time.monotonic() + _MAX_SECONDS
        with _native_inventory_snapshot(backend, inventory_role=inventory_role, deadline=deadline) as (conn, configured_schema):
            _before_query(conn, deadline, postgres=True)
            database = conn.execute("SELECT current_database() AS name").fetchone()["name"]
            _before_query(conn, deadline, postgres=True)
            schemas = [
                row["nspname"] for row in conn.execute(
                    "SELECT nspname FROM pg_namespace WHERE left(nspname,3)<>'pg_' AND nspname<>'information_schema' "
                    "ORDER BY nspname LIMIT %s", (_MAX_SCHEMAS + 1,),
                ).fetchall()
            ]
            if len(schemas) > _MAX_SCHEMAS or configured_schema not in schemas:
                raise ValueError(_UNPROVEN)
            catalogs = []
            for schema in schemas:
                _remaining(deadline)
                names = _postgres_schema(conn, schema, inventory_role, deadline=deadline)
                catalogs.append(_summarize(
                    conn, _pg_route_descriptor(conn, schema, database=database), names, schema=schema,
                    expected_owner=expected_owner if schema == configured_schema else None, deadline=deadline,
                    inventory_role=inventory_role, budget=budget, allow_prepared=schema == configured_schema,
                ))
        _remaining(deadline)
        return catalogs
    except (ValueError, TypeError, LookupError, AttributeError, RuntimeError, Error):
        raise NativeStorageUnavailable(_UNPROVEN) from None
