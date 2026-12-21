from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any, cast

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.DB_Management.schema_once import ensure_once
from tldw_Server_API.app.core.RPG.constants import (
    RPG_EVENT_SCHEMA_VERSION,
    RPG_REDUCER_VERSION,
    RPG_SNAPSHOT_SCHEMA_VERSION,
    RPG_SOURCE_TYPES,
)
from tldw_Server_API.app.core.RPG.custom_rules import choose_rules
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.events import canonical_request_hash
from tldw_Server_API.app.core.RPG.generation import GenerationConfig, GenerationRequest, GenerationState
from tldw_Server_API.app.core.RPG.models import (
    RPGCampaign,
    RPGSession,
    RPGSessionEvent,
    RPGSnapshotRecord,
    RPGSnapshotState,
    RPGSourceType,
)
from tldw_Server_API.app.core.RPG.proposals import RPGProposalRecord
from tldw_Server_API.app.core.RPG.rules.refs import (
    RulesPackRef,
    RulesPackRefReplacementResult,
    normalize_rules_pack_ref_payloads,
    rules_pack_ref_from_dict,
    rules_pack_ref_to_dict,
)


@dataclass(frozen=True, slots=True)
class CommitEventsResult:
    events: list[RPGSessionEvent]
    replayed: bool


@dataclass(frozen=True, slots=True)
class CampaignUpdateResult:
    campaign: RPGCampaign
    replayed: bool


@dataclass(frozen=True, slots=True)
class SessionUpdateResult:
    session: RPGSession
    replayed: bool


@dataclass(frozen=True, slots=True)
class SnapshotRebuildResult:
    snapshot: RPGSnapshotRecord
    event_count: int
    replayed: bool


# Every table ensure_schema() creates, so a partially built database fails
# verification instead of being accepted from the memo.
_RPG_TENANT = "owner_user_id::text = NULLIF(current_setting('app.current_user_id', true), '')"
_RPG_REQUIRED_TABLES = (
    "rpg_campaigns",
    "rpg_sessions",
    "rpg_session_proposals",
    "rpg_session_events",
    "rpg_idempotency_records",
    "rpg_session_snapshots",
)


class RPGRepository:
    """Persistence adapter for RPG campaign/session state in a user's ChaChaNotes DB."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    @classmethod
    def initialized(cls, db: CharactersRAGDB) -> RPGRepository:
        """Return a repository whose tables exist, creating them once per process.

        This is called per request from the RPG endpoints. ensure_schema() is
        idempotent but issues ten DDL statements, so it is de-duplicated per
        database file rather than repeated on every call.
        """
        repo = cls(db)
        if db.backend_type == BackendType.POSTGRESQL:
            # PostgreSQL shares one schema across owners and has no SQLite file identity.
            if not repo._schema_present():
                repo.ensure_schema()
            return repo
        ensure_once(
            "rpg",
            getattr(db, "db_path_str", None),
            repo.ensure_schema,
            verify=repo._schema_present,
        )
        return repo

    def _schema_present(self) -> bool:
        """Cheap check that this database still has the RPG tables.

        Checks the whole set rather than one table, so a database holding only
        part of the schema is rebuilt instead of being accepted. Failures
        propagate to :func:`ensure_once`, which logs them and rebuilds.
        """
        with self.db.transaction() as conn:
            if self.db.backend_type == BackendType.POSTGRESQL:
                return self._postgres_schema_ready(conn)
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?, ?, ?, ?, ?)",
                _RPG_REQUIRED_TABLES,
            ).fetchall()
        return {row["name"] for row in rows}.issuperset(_RPG_REQUIRED_TABLES)

    @staticmethod
    def _postgres_schema_ready(conn: Any) -> bool:
        """Require one enforced read/write tenant policy per RPG table, including for its owner."""
        rows = conn.execute(
            """
            SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,
                   p.policyname, p.permissive, p.roles::text AS policy_roles, p.cmd, p.qual, p.with_check
            FROM pg_catalog.pg_class AS c
            LEFT JOIN pg_catalog.pg_policies AS p ON p.tablename = c.relname AND p.schemaname = current_schema()
            WHERE c.relnamespace = current_schema()::regnamespace AND c.relkind = 'r'
                AND c.relname IN (?, ?, ?, ?, ?, ?)
            """,
            _RPG_REQUIRED_TABLES,
        ).fetchall()
        normalize = ChaChaContext.normalize_postgres_catalog_expression
        expected = normalize(_RPG_TENANT)
        return len(rows) == len(_RPG_REQUIRED_TABLES) and all(
            row["relrowsecurity"] and row["relforcerowsecurity"]
            and row["policyname"] == "rpg_tenant" and row["permissive"] == "PERMISSIVE"
            and row["policy_roles"] == "{public}" and row["cmd"] == "ALL"
            and normalize(row["qual"]) == expected and normalize(row["with_check"]) == expected
            for row in rows
        )

    def _insert_with_id(self, conn: Any, statement: str, params: tuple[Any, ...]) -> int:
        """Return the identity from this insert on its transaction connection."""
        if self.db.backend_type == BackendType.POSTGRESQL:
            return int(conn.execute(statement + " RETURNING id", params).fetchone()["id"])
        return int(conn.execute(statement, params).lastrowid)

    def ensure_schema(self) -> None:
        """Create the RPG tables using the active ChaCha backend."""
        postgres = self.db.backend_type == BackendType.POSTGRESQL
        statements = (
            """
            CREATE TABLE IF NOT EXISTS rpg_campaigns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                default_adapter_key TEXT NOT NULL,
                default_adapter_version TEXT NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                linked_rules_pack_refs_json TEXT NOT NULL DEFAULT '[]',
                version INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS rpg_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_id INTEGER NOT NULL REFERENCES rpg_campaigns(id) ON DELETE CASCADE,
                owner_user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                adapter_key TEXT NOT NULL,
                adapter_version TEXT NOT NULL,
                authority_settings_json TEXT NOT NULL DEFAULT '{}',
                linked_chat_id INTEGER,
                active_rules_pack_refs_json TEXT NOT NULL DEFAULT '[]',
                current_snapshot_version INTEGER NOT NULL DEFAULT 0,
                last_event_sequence INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS rpg_session_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES rpg_sessions(id) ON DELETE CASCADE,
                owner_user_id INTEGER NOT NULL,
                base_event_sequence INTEGER NOT NULL,
                base_snapshot_version INTEGER NOT NULL,
                proposed_events_json TEXT NOT NULL,
                patch_json TEXT,
                rationale TEXT,
                confidence REAL,
                source_type TEXT NOT NULL,
                source_actor_id TEXT,
                model_metadata_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                review_notes TEXT,
                created_at TEXT NOT NULL,
                applied_at TEXT,
                rejected_at TEXT,
                CHECK(source_type IN ('user', 'system', 'mcp', 'model', 'import')),
                CHECK(status IN ('pending', 'applied', 'rejected', 'expired', 'conflicted'))
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS rpg_session_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES rpg_sessions(id) ON DELETE CASCADE,
                owner_user_id INTEGER NOT NULL,
                sequence_number INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                event_payload_json TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_actor_id TEXT,
                source_label TEXT,
                operation_id INTEGER,
                event_schema_version TEXT NOT NULL,
                adapter_key TEXT NOT NULL,
                adapter_version TEXT NOT NULL,
                proposal_id INTEGER REFERENCES rpg_session_proposals(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL,
                UNIQUE(owner_user_id, session_id, sequence_number),
                CHECK(source_type IN ('user', 'system', 'mcp', 'model', 'import'))
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS rpg_idempotency_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id INTEGER NOT NULL,
                session_id INTEGER REFERENCES rpg_sessions(id) ON DELETE CASCADE,
                source_type TEXT NOT NULL,
                operation_scope TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                request_payload_hash TEXT NOT NULL,
                event_ids_json TEXT NOT NULL DEFAULT '[]',
                response_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                UNIQUE(owner_user_id, source_type, operation_scope, idempotency_key),
                CHECK(source_type IN ('user', 'system', 'mcp', 'model', 'import'))
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS rpg_session_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES rpg_sessions(id) ON DELETE CASCADE,
                owner_user_id INTEGER NOT NULL,
                snapshot_version INTEGER NOT NULL,
                last_event_sequence INTEGER NOT NULL,
                reducer_version TEXT NOT NULL,
                snapshot_schema_version TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                diagnostics_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(owner_user_id, session_id, snapshot_version)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_rpg_sessions_campaign ON rpg_sessions(owner_user_id, campaign_id)",
            "CREATE INDEX IF NOT EXISTS idx_rpg_proposals_session ON rpg_session_proposals(owner_user_id, session_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_rpg_events_session ON rpg_session_events(owner_user_id, session_id, sequence_number)",
            "CREATE INDEX IF NOT EXISTS idx_rpg_snapshots_latest ON rpg_session_snapshots(owner_user_id, session_id, snapshot_version DESC)",
        )
        with self.db.transaction() as conn:
            if postgres:
                # Serialize concurrent first requests during transactional catalog creation.
                conn.execute("SELECT pg_advisory_xact_lock(hashtext('tldw.rpg.schema'))")
            else:
                conn.execute("PRAGMA foreign_keys = ON")
            for statement in statements:
                if postgres:
                    statement = statement.replace(
                        "INTEGER PRIMARY KEY AUTOINCREMENT", "INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY"
                    ).replace("linked_chat_id INTEGER", "linked_chat_id TEXT")
                conn.execute(statement)
            if postgres:
                # Upgrade existing RPG installations under the same transactional schema lock.
                for table in _RPG_REQUIRED_TABLES:
                    conn.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
                    conn.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
                    conn.execute(f"DROP POLICY IF EXISTS rpg_tenant ON {table}")
                    conn.execute(
                        f"CREATE POLICY rpg_tenant ON {table} USING ({_RPG_TENANT}) WITH CHECK ({_RPG_TENANT})"
                    )
                if not self._postgres_schema_ready(conn):
                    raise RPGError("invalid_rpg_tenant_policies")
        logger.debug("RPG repository schema ensured")

    def create_campaign(
        self,
        owner_user_id: int,
        title: str,
        description: str | None,
        default_adapter_key: str,
        default_adapter_version: str,
        settings: dict[str, Any],
        linked_rules_pack_refs: list[dict[str, Any]],
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RPGCampaign:
        self._validate_source_type(source_type)
        operation_scope = "campaigns"
        now = self._now()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                campaign_id = int(self._from_json(self._row_value(replay, "response_json"))["campaign_id"])
                return self._get_campaign_with_conn(conn, owner_user_id, campaign_id)

            campaign_id = self._insert_with_id(
                conn,
                """
                INSERT INTO rpg_campaigns (
                    owner_user_id, title, description, default_adapter_key, default_adapter_version,
                    settings_json, linked_rules_pack_refs_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_user_id,
                    title,
                    description,
                    default_adapter_key,
                    default_adapter_version,
                    self._to_json(settings),
                    self._to_json(linked_rules_pack_refs),
                    now,
                    now,
                ),
            )
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response={"campaign_id": campaign_id},
                created_at=now,
            )
            return self._get_campaign_with_conn(conn, owner_user_id, campaign_id)

    def create_session(
        self,
        owner_user_id: int,
        campaign_id: int,
        title: str,
        adapter_key: str,
        adapter_version: str,
        authority_settings: dict[str, Any],
        linked_chat_id: str | int | None,
        active_rules_pack_refs: list[dict[str, Any]],
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
        continue_from: tuple[int, int] | None = None,
        branch_from: tuple[int, int] | None = None,
    ) -> RPGSession:
        self._validate_source_type(source_type)
        operation_scope = f"campaign:{campaign_id}:sessions"
        now = self._now()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                session_id = int(self._from_json(self._row_value(replay, "response_json"))["session_id"])
                return self._get_session_with_conn(conn, owner_user_id, session_id)

            campaign = self._get_campaign_with_conn(conn, owner_user_id, campaign_id)
            initial = RPGSnapshotState(custom_rules=campaign.settings.get("custom_rules"))
            diagnostics: dict[str, Any] = {"initial": True}
            if branch_from is not None and (continue_from is not None or source_type != "user" or linked_chat_id is not None):
                raise RPGValidationError("invalid_branch_request")
            selected = branch_from if branch_from is not None else continue_from
            if selected is not None:
                parent_id, version = selected
                parent = self._get_session_with_conn(conn, owner_user_id, parent_id)
                if parent.campaign_id != campaign_id:
                    raise RPGNotFoundError("rpg_session_not_found")
                if (parent.adapter_key, parent.adapter_version) != (adapter_key, adapter_version):
                    raise RPGConflictError("continuation_adapter_mismatch")
                if branch_from is None and parent.current_snapshot_version != version:
                    raise RPGConflictError("stale_snapshot_version")
                checkpoint = self._snapshot_by_version_with_conn(conn, owner_user_id, parent_id, version)
                prior = RPGSnapshotState(**checkpoint.snapshot_json)
                initial = prior.for_continuation()
                origin = {"session_id": parent_id, "snapshot_version": version}
                if branch_from is None:
                    diagnostics["continued_from"] = origin
                else:
                    initial = replace(initial, rolls=prior.rolls)
                    diagnostics["branched_from"] = {
                        **origin,
                        "last_event_sequence": checkpoint.last_event_sequence,
                        "linked_chat_id_at_checkpoint": checkpoint.diagnostics_json.get("linked_chat_id_at_checkpoint"),
                        "linked_chat_id_at_branch": parent.linked_chat_id,
                    }
            session_id = self._insert_with_id(
                conn,
                """
                INSERT INTO rpg_sessions (
                    campaign_id, owner_user_id, title, adapter_key, adapter_version,
                    authority_settings_json, linked_chat_id, active_rules_pack_refs_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    campaign_id,
                    owner_user_id,
                    title,
                    adapter_key,
                    adapter_version,
                    self._to_json(authority_settings),
                    linked_chat_id,
                    self._to_json(active_rules_pack_refs),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO rpg_session_snapshots (
                    session_id, owner_user_id, snapshot_version, last_event_sequence,
                    reducer_version, snapshot_schema_version, snapshot_json, diagnostics_json, created_at
                ) VALUES (?, ?, 0, 0, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    owner_user_id,
                    RPG_REDUCER_VERSION,
                    RPG_SNAPSHOT_SCHEMA_VERSION,
                    self._to_json(asdict(initial)),
                    self._to_json(diagnostics),
                    now,
                ),
            )
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response={"session_id": session_id},
                created_at=now,
            )
            return self._get_session_with_conn(conn, owner_user_id, session_id)

    def get_session(self, owner_user_id: int, session_id: int) -> RPGSession:
        with self.db.transaction() as conn:
            return self._get_session_with_conn(conn, owner_user_id, session_id)

    def get_campaign(self, owner_user_id: int, campaign_id: int) -> RPGCampaign:
        with self.db.transaction() as conn:
            return self._get_campaign_with_conn(conn, owner_user_id, campaign_id)

    def replay_create_session(
        self,
        owner_user_id: int,
        campaign_id: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RPGSession | None:
        self._validate_source_type(source_type)
        operation_scope = f"campaign:{campaign_id}:sessions"
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is None:
                return None
            self._ensure_replay_hash(replay, request_payload_hash)
            session_id = int(self._from_json(self._row_value(replay, "response_json"))["session_id"])
            return self._get_session_with_conn(conn, owner_user_id, session_id)

    def replay_campaign_rules_pack_refs(
        self,
        owner_user_id: int,
        campaign_id: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RulesPackRefReplacementResult | None:
        self._validate_source_type(source_type)
        operation_scope = f"campaign:{campaign_id}:rules_pack_refs"
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is None:
                return None
            self._ensure_replay_hash(replay, request_payload_hash)
            return self._rules_pack_ref_replacement_result_from_response(replay, replayed=True)

    def replace_campaign_rules_pack_refs(
        self,
        owner_user_id: int,
        campaign_id: int,
        rules_pack_refs: list[dict[str, Any]],
        expected_version: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RulesPackRefReplacementResult:
        self._validate_source_type(source_type)
        operation_scope = f"campaign:{campaign_id}:rules_pack_refs"
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                return self._rules_pack_ref_replacement_result_from_response(replay, replayed=True)

            campaign = self._get_campaign_with_conn(conn, owner_user_id, campaign_id)
            if campaign.version != expected_version:
                raise RPGConflictError("stale_rules_pack_ref_version")

            refs = normalize_rules_pack_ref_payloads(
                rules_pack_refs,
                existing_refs=campaign.linked_rules_pack_refs,
                now=now_dt,
            )
            refs_json = [rules_pack_ref_to_dict(ref) for ref in refs]
            next_version = expected_version + 1
            cursor = conn.execute(
                """
                UPDATE rpg_campaigns
                SET linked_rules_pack_refs_json = ?, version = version + 1, updated_at = ?
                WHERE id = ? AND owner_user_id = ? AND version = ?
                """,
                (self._to_json(refs_json), now, campaign_id, owner_user_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("stale_rules_pack_ref_version")
            response = {"refs": refs_json, "version": next_version}
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=None,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response=response,
                created_at=now,
            )
            return RulesPackRefReplacementResult(refs=refs, version=next_version)

    def replay_session_rules_pack_refs(
        self,
        owner_user_id: int,
        session_id: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RulesPackRefReplacementResult | None:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:rules_pack_refs"
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is None:
                return None
            self._ensure_replay_hash(replay, request_payload_hash)
            return self._rules_pack_ref_replacement_result_from_response(replay, replayed=True)

    def replace_session_rules_pack_refs(
        self,
        owner_user_id: int,
        session_id: int,
        rules_pack_refs: list[dict[str, Any]],
        expected_version: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> RulesPackRefReplacementResult:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:rules_pack_refs"
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                return self._rules_pack_ref_replacement_result_from_response(replay, replayed=True)

            session = self._get_session_with_conn(conn, owner_user_id, session_id)
            if session.version != expected_version:
                raise RPGConflictError("stale_rules_pack_ref_version")

            refs = normalize_rules_pack_ref_payloads(
                rules_pack_refs,
                existing_refs=session.active_rules_pack_refs,
                now=now_dt,
            )
            refs_json = [rules_pack_ref_to_dict(ref) for ref in refs]
            next_version = expected_version + 1
            cursor = conn.execute(
                """
                UPDATE rpg_sessions
                SET active_rules_pack_refs_json = ?, version = version + 1, updated_at = ?
                WHERE id = ? AND owner_user_id = ? AND version = ?
                """,
                (self._to_json(refs_json), now, session_id, owner_user_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("stale_rules_pack_ref_version")
            response = {"refs": refs_json, "version": next_version}
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response=response,
                created_at=now,
            )
            return RulesPackRefReplacementResult(refs=refs, version=next_version)

    def get_event(self, owner_user_id: int, event_id: int) -> RPGSessionEvent:
        with self.db.transaction() as conn:
            return self._get_event_with_conn(conn, owner_user_id, event_id)

    def get_latest_snapshot(self, owner_user_id: int, session_id: int) -> RPGSnapshotRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM rpg_session_snapshots
                WHERE owner_user_id = ? AND session_id = ?
                ORDER BY snapshot_version DESC
                LIMIT 1
                """,
                (owner_user_id, session_id),
            ).fetchone()
            if row is None:
                raise RPGNotFoundError("rpg_snapshot_not_found")
            return self._snapshot_from_row(row)

    def get_party_snapshot(self, owner_user_id: int, session_id: int) -> tuple[dict[str, Any], RPGSnapshotRecord]:
        """Read the grant list and its snapshot together, including under READ COMMITTED."""
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT c.settings_json, snap.*
                FROM rpg_sessions AS s
                JOIN rpg_campaigns AS c ON c.id = s.campaign_id AND c.owner_user_id = s.owner_user_id
                JOIN rpg_session_snapshots AS snap ON snap.session_id = s.id
                    AND snap.owner_user_id = s.owner_user_id AND snap.snapshot_version = s.current_snapshot_version
                WHERE s.owner_user_id = ? AND s.id = ? AND s.status = 'active' AND c.status = 'active'
                """,
                (owner_user_id, session_id),
            ).fetchone()
            if row is None:
                raise RPGNotFoundError("shared_session_unavailable")
            return self._from_json(self._row_value(row, "settings_json"), {}), self._snapshot_from_row(row)

    def create_proposal(
        self,
        owner_user_id: int,
        session_id: int,
        base_event_sequence: int,
        base_snapshot_version: int,
        proposed_events: list[dict[str, Any]],
        source_type: str,
        source_actor_id: str | None,
        model_metadata: dict[str, Any],
        idempotency_key: str,
        request_payload_hash: str,
        chat_reply: tuple[str, str] | None = None,
    ) -> RPGProposalRecord:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:proposals"
        now = self._now()
        with self.db.transaction() as conn:
            if chat_reply is not None:
                self._require_chat_reply(conn, owner_user_id, session_id, *chat_reply)
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                proposal_id = int(self._from_json(self._row_value(replay, "response_json"))["proposal_id"])
                return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

            session = self._active_session(conn, owner_user_id, session_id)
            if session.last_event_sequence != base_event_sequence:
                raise RPGConflictError("stale_event_sequence")
            if session.current_snapshot_version != base_snapshot_version:
                raise RPGConflictError("stale_snapshot_version")

            proposal_id = self._insert_with_id(
                conn,
                """
                INSERT INTO rpg_session_proposals (
                    session_id, owner_user_id, base_event_sequence, base_snapshot_version,
                    proposed_events_json, patch_json, rationale, confidence, source_type,
                    source_actor_id, model_metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    owner_user_id,
                    base_event_sequence,
                    base_snapshot_version,
                    self._to_json(proposed_events),
                    source_type,
                    source_actor_id,
                    self._to_json(model_metadata),
                    now,
                ),
            )
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=session_id,
                source_type=source_type,
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response={"proposal_id": proposal_id},
                created_at=now,
            )
            return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

    def get_proposal(self, owner_user_id: int, proposal_id: int) -> RPGProposalRecord:
        with self.db.transaction() as conn:
            return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

    def list_campaigns(
        self,
        owner_user_id: int,
        *,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGCampaign], int]:
        clauses = ["owner_user_id = ?"]
        params: list[Any] = [owner_user_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = " AND ".join(clauses)
        # Interpolated SQL fragments are static clause strings built from fixed literals;
        # all user values are bound via ? parameters (safe dynamic SQL, hence nosec B608).
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM rpg_campaigns WHERE {where} ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",  # nosec B608
                (*params, limit, offset),
            ).fetchall()
            total = int(conn.execute(f"SELECT COUNT(*) AS total FROM rpg_campaigns WHERE {where}", params).fetchone()["total"])  # nosec B608
        return [self._campaign_from_row(row) for row in rows], total

    def list_sessions(
        self,
        owner_user_id: int,
        *,
        campaign_id: int | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGSession], int]:
        clauses = ["owner_user_id = ?"]
        params: list[Any] = [owner_user_id]
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = " AND ".join(clauses)
        # Interpolated SQL fragments are static clause strings built from fixed literals;
        # all user values are bound via ? parameters (safe dynamic SQL, hence nosec B608).
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM rpg_sessions WHERE {where} ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",  # nosec B608
                (*params, limit, offset),
            ).fetchall()
            total = int(conn.execute(f"SELECT COUNT(*) AS total FROM rpg_sessions WHERE {where}", params).fetchone()["total"])  # nosec B608
        return [self._session_from_row(row) for row in rows], total

    def count_campaign_sessions(self, owner_user_id: int, campaign_id: int) -> int:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM rpg_sessions WHERE owner_user_id = ? AND campaign_id = ?",
                (owner_user_id, campaign_id),
            ).fetchone()
        return int(row["total"])

    def count_pending_proposals(self, owner_user_id: int, session_id: int) -> int:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM rpg_session_proposals WHERE owner_user_id = ? AND session_id = ? AND status = 'pending'",
                (owner_user_id, session_id),
            ).fetchone()
        return int(row["total"])

    def list_events(
        self,
        owner_user_id: int,
        session_id: int,
        *,
        after_sequence: int = 0,
        limit: int = 50,
        source_type: str | None = None,
        event_type: str | None = None,
    ) -> list[RPGSessionEvent]:
        clauses = ["owner_user_id = ?", "session_id = ?", "sequence_number > ?"]
        params: list[Any] = [owner_user_id, session_id, after_sequence]
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        # Interpolated SQL fragments are static clause strings built from fixed literals;
        # all user values are bound via ? parameters (safe dynamic SQL, hence nosec B608).
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM rpg_session_events WHERE {' AND '.join(clauses)} ORDER BY sequence_number ASC LIMIT ?",  # nosec B608
                (*params, limit),
            ).fetchall()
        return [self._event_from_row(row) for row in rows]

    def list_proposals(
        self,
        owner_user_id: int,
        session_id: int,
        *,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGProposalRecord], int]:
        clauses = ["owner_user_id = ?", "session_id = ?"]
        params: list[Any] = [owner_user_id, session_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = " AND ".join(clauses)
        # Interpolated SQL fragments are static clause strings built from fixed literals;
        # all user values are bound via ? parameters (safe dynamic SQL, hence nosec B608).
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM rpg_session_proposals WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",  # nosec B608
                (*params, limit, offset),
            ).fetchall()
            total = int(conn.execute(f"SELECT COUNT(*) AS total FROM rpg_session_proposals WHERE {where}", params).fetchone()["total"])  # nosec B608
        return [self._proposal_from_row(row) for row in rows], total

    def get_snapshot_by_version(
        self,
        owner_user_id: int,
        session_id: int,
        snapshot_version: int,
    ) -> RPGSnapshotRecord:
        with self.db.transaction() as conn:
            return self._snapshot_by_version_with_conn(conn, owner_user_id, session_id, snapshot_version)

    @contextmanager
    def party_write(self, owner_user_id: int, session_id: int) -> Iterator[None]:
        """Hold a campaign row write lock across the membership check and admitted event."""
        with self.db.transaction() as conn:
            conn.execute(
                """UPDATE rpg_campaigns SET version = version
                   WHERE owner_user_id = ? AND id = (
                       SELECT campaign_id FROM rpg_sessions WHERE id = ? AND owner_user_id = ?
                   )""",
                (owner_user_id, session_id, owner_user_id),
            )
            yield

    def update_campaign(
        self,
        owner_user_id: int,
        campaign_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        expected_version: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
        generation_config: GenerationConfig | None = None,
        generation_request: GenerationRequest | None = None,
        change_rules: bool = False,
        custom_rules: dict[str, Any] | None = None,
        party_change: tuple[int, dict[str, Any]] | None = None,
    ) -> CampaignUpdateResult:
        self._validate_source_type(source_type)
        operation_scope = f"campaign:{campaign_id}:update"
        now = self._now()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=None, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                replayed_id = int(self._from_json(self._row_value(replay, "response_json"))["campaign_id"])
                return CampaignUpdateResult(campaign=self._get_campaign_with_conn(conn, owner_user_id, replayed_id), replayed=True)

            campaign = self._get_campaign_with_conn(conn, owner_user_id, campaign_id)
            if campaign.version != expected_version:
                raise RPGConflictError("stale_version")
            settings = choose_rules(campaign.settings, custom_rules) if change_rules else campaign.settings
            if generation_config or generation_request:
                if campaign.status != "active" or (generation_config and generation_request):
                    raise RPGValidationError("invalid_generation_update")
                generation = GenerationState.model_validate(settings.get("generation", {}))
                if generation_config:
                    generation.config = generation_config
                if generation_request:
                    generation.reserve(generation_request)
                settings = {**settings, "generation": generation.model_dump()}
            if party_change:
                sid, member = party_change
                members = settings.setdefault("party", {}).setdefault(str(sid), {})
                uid = str(member["user_id"])
                if member["role"] == "revoke":
                    members.pop(uid, None)
                else:
                    if len(members) >= 100 and uid not in members:
                        raise RPGValidationError("party_full")
                    members[uid] = member
            cursor = conn.execute(
                """
                UPDATE rpg_campaigns
                SET settings_json = ?, title = COALESCE(?, title), description = COALESCE(?, description),
                    status = COALESCE(?, status), version = version + 1, updated_at = ?
                WHERE id = ? AND owner_user_id = ? AND version = ?
                """,
                (self._to_json(settings), title, description, status, now, campaign_id, owner_user_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("stale_version")
            self._insert_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=None, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash, event_ids=[],
                response={"campaign_id": campaign_id}, created_at=now,
            )
            return CampaignUpdateResult(campaign=self._get_campaign_with_conn(conn, owner_user_id, campaign_id), replayed=False)

    def _require_roleplay_chat(self, conn: Any, owner_user_id: int, chat_id: str) -> None:
        """Use native Resume eligibility and ownership rather than a second chat policy."""
        try:
            state = self.db.conversation_resume_store.get_roleplay_resume_state(
                chat_id, conn=conn, owner_client_id=str(owner_user_id)
            )
        except NotFoundError as exc:
            raise RPGNotFoundError("rpg_chat_not_found") from exc
        chat = state["conversation"]
        if chat.get("scope_type") not in (None, "global") or chat.get("workspace_id") is not None:
            raise RPGNotFoundError("rpg_chat_not_found")
        if not state["resume_eligible"]:
            raise RPGValidationError("rpg_chat_not_resumable")

    def require_linked_chat(self, owner_user_id: int, session_id: int, chat_id: str) -> None:
        """Recheck the owner and active link at the point of disclosure."""
        with self.db.transaction() as conn:
            self._require_linked_chat(conn, owner_user_id, session_id, chat_id)

    def _require_linked_chat(self, conn: Any, owner_user_id: int, session_id: int, chat_id: str) -> None:
        session = self._get_session_with_conn(conn, owner_user_id, session_id)
        if session.linked_chat_id != chat_id:
            raise RPGNotFoundError("rpg_chat_not_found")
        self._require_roleplay_chat(conn, owner_user_id, chat_id)

    def _require_chat_reply(
        self, conn: Any, owner_user_id: int, session_id: int, chat_id: str, message_id: str,
    ) -> None:
        """Validate the saved completion within the proposal transaction, including retries."""
        self._require_linked_chat(conn, owner_user_id, session_id, chat_id)
        row = conn.execute(
            """SELECT history_admission_json FROM messages
               WHERE id = ? AND conversation_id = ? AND client_id = ?
                 AND sender = 'assistant' AND deleted = FALSE AND version = 1""",
            (message_id, chat_id, str(owner_user_id)),
        ).fetchone()
        authority = self._from_json(self._row_value(row, "history_admission_json"), {}) if row else {}
        completion = authority.get("roleplay_completion_v1") if isinstance(authority, dict) else None
        request = completion.get("request") if isinstance(completion, dict) else None
        if not isinstance(request, dict) or request.get("rpg_session_id") != session_id:
            raise RPGNotFoundError("rpg_reply_not_found")

    def update_session(
        self,
        owner_user_id: int,
        session_id: int,
        *,
        title: str | None = None,
        status: str | None = None,
        expected_version: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
        change_chat: bool = False,
        linked_chat_id: str | None = None,
    ) -> SessionUpdateResult:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:update"
        now = self._now()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                replayed_id = int(self._from_json(self._row_value(replay, "response_json"))["session_id"])
                return SessionUpdateResult(session=self._get_session_with_conn(conn, owner_user_id, replayed_id), replayed=True)

            session = self._get_session_with_conn(conn, owner_user_id, session_id)
            if session.version != expected_version:
                raise RPGConflictError("stale_version")
            if change_chat and linked_chat_id is not None:
                self._require_roleplay_chat(conn, owner_user_id, linked_chat_id)
            # Prefix text so SQLite's legacy INTEGER affinity preserves numeric-looking IDs.
            stored_link = f"chat:{linked_chat_id}" if linked_chat_id is not None else None
            cursor = conn.execute(
                """
                UPDATE rpg_sessions
                SET title = COALESCE(?, title), status = COALESCE(?, status),
                    linked_chat_id = CASE WHEN ? THEN ? ELSE linked_chat_id END,
                    version = version + 1, updated_at = ?
                WHERE id = ? AND owner_user_id = ? AND version = ?
                """,
                (title, status, change_chat, stored_link, now, session_id, owner_user_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("stale_version")
            self._insert_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash, event_ids=[],
                response={"session_id": session_id}, created_at=now,
            )
            return SessionUpdateResult(session=self._get_session_with_conn(conn, owner_user_id, session_id), replayed=False)

    def update_session_authority_settings(
        self,
        owner_user_id: int,
        session_id: int,
        *,
        authority_settings: dict[str, Any],
        expected_version: int,
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> SessionUpdateResult:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:authority_settings"
        now = self._now()
        with self.db.transaction() as conn:
            replay = self._find_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                replayed_id = int(self._from_json(self._row_value(replay, "response_json"))["session_id"])
                return SessionUpdateResult(session=self._get_session_with_conn(conn, owner_user_id, replayed_id), replayed=True)

            session = self._get_session_with_conn(conn, owner_user_id, session_id)
            if session.version != expected_version:
                raise RPGConflictError("stale_version")
            cursor = conn.execute(
                """
                UPDATE rpg_sessions
                SET authority_settings_json = ?, version = version + 1, updated_at = ?
                WHERE id = ? AND owner_user_id = ? AND version = ?
                """,
                (self._to_json(authority_settings), now, session_id, owner_user_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("stale_version")
            self._insert_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                operation_scope=operation_scope, idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash, event_ids=[],
                response={"session_id": session_id}, created_at=now,
            )
            return SessionUpdateResult(session=self._get_session_with_conn(conn, owner_user_id, session_id), replayed=False)

    def rebuild_session_snapshot(
        self,
        owner_user_id: int,
        session_id: int,
        *,
        reduce_fn: Callable[[RPGSnapshotState, list[dict[str, Any]]], RPGSnapshotState],
        idempotency_key: str,
        request_payload_hash: str,
        source_type: str,
    ) -> SnapshotRebuildResult:
        self._validate_source_type(source_type)
        operation_scope = f"session:{session_id}:snapshot_rebuild"
        now = self._now()
        try:
            with self.db.transaction() as conn:
                replay = self._find_idempotency_record(
                    conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                    operation_scope=operation_scope, idempotency_key=idempotency_key,
                )
                if replay is not None:
                    self._ensure_replay_hash(replay, request_payload_hash)
                    response = self._from_json(self._row_value(replay, "response_json"))
                    return SnapshotRebuildResult(
                        snapshot=self._snapshot_by_version_with_conn(
                            conn, owner_user_id, session_id, int(response["snapshot_version"])
                        ),
                        event_count=int(response["event_count"]),
                        replayed=True,
                    )

                session = self._get_session_with_conn(conn, owner_user_id, session_id)
                rows = conn.execute(
                    "SELECT * FROM rpg_session_events WHERE owner_user_id = ? AND session_id = ? ORDER BY sequence_number ASC",
                    (owner_user_id, session_id),
                ).fetchall()
                events = [self._event_from_row(row) for row in rows]
                # source_type is included because validate_event_envelope() rejects
                # envelopes without a valid source_type; persisted rows are CHECK-constrained.
                reducer_events = [
                    {"event_type": e.event_type, "event_payload": e.event_payload, "source_type": e.source_type}
                    for e in events
                ]
                # Version zero is immutable and survives independently of the parent.
                baseline = self._snapshot_by_version_with_conn(conn, owner_user_id, session_id, 0)
                state = reduce_fn(RPGSnapshotState(**baseline.snapshot_json), reducer_events)
                next_version = session.current_snapshot_version + 1
                last_sequence = events[-1].sequence_number if events else session.last_event_sequence
                diagnostics = {
                    "rebuilt": True,
                    "linked_chat_id_at_checkpoint": session.linked_chat_id,
                    "event_count": len(events),
                    "previous_snapshot_version": session.current_snapshot_version,
                }
                conn.execute(
                    """
                    INSERT INTO rpg_session_snapshots (
                        session_id, owner_user_id, snapshot_version, last_event_sequence,
                        reducer_version, snapshot_schema_version, snapshot_json, diagnostics_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, owner_user_id, next_version, last_sequence,
                        RPG_REDUCER_VERSION, RPG_SNAPSHOT_SCHEMA_VERSION,
                        self._to_json(asdict(state)), self._to_json(diagnostics), now,
                    ),
                )
                cursor = conn.execute(
                    """
                    UPDATE rpg_sessions
                    SET last_event_sequence = CASE WHEN last_event_sequence < ? THEN ? ELSE last_event_sequence END,
                        current_snapshot_version = ?,
                        version = version + 1, updated_at = ?
                    WHERE id = ? AND owner_user_id = ? AND current_snapshot_version = ? AND version = ?
                    """,
                    (last_sequence, last_sequence, next_version, now, session_id, owner_user_id,
                     session.current_snapshot_version, session.version),
                )
                if cursor.rowcount != 1:
                    raise RPGConflictError("stale_session_cursor")
                self._insert_idempotency_record(
                    conn, owner_user_id=owner_user_id, session_id=session_id, source_type=source_type,
                    operation_scope=operation_scope, idempotency_key=idempotency_key,
                    request_payload_hash=request_payload_hash, event_ids=[],
                    response={"snapshot_version": next_version, "event_count": len(events)}, created_at=now,
                )
                return SnapshotRebuildResult(
                    snapshot=self._snapshot_by_version_with_conn(conn, owner_user_id, session_id, next_version),
                    event_count=len(events),
                    replayed=False,
                )
        except (sqlite3.IntegrityError, UniqueConstraintError) as exc:
            raise RPGConflictError("snapshot_version_conflict") from exc

    def mark_proposal_applied(
        self,
        owner_user_id: int,
        proposal_id: int,
        review_notes: str | None,
    ) -> RPGProposalRecord:
        now = self._now()
        with self.db.transaction() as conn:
            proposal = self._get_proposal_with_conn(conn, owner_user_id, proposal_id)
            cursor = conn.execute(
                """
                UPDATE rpg_session_proposals
                SET status = 'applied', applied_at = ?, review_notes = COALESCE(?, review_notes)
                WHERE id = ? AND owner_user_id = ? AND status = 'pending'
                """,
                (now, review_notes, proposal.id, owner_user_id),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("proposal_not_pending")
            return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

    def mark_proposal_rejected(
        self,
        owner_user_id: int,
        proposal_id: int,
        idempotency_key: str,
        review_notes: str | None,
    ) -> RPGProposalRecord:
        now = self._now()
        request_payload_hash = canonical_request_hash({"proposal_id": proposal_id, "review_notes": review_notes})
        operation_scope = f"proposal:{proposal_id}:reject"
        with self.db.transaction() as conn:
            proposal = self._get_proposal_with_conn(conn, owner_user_id, proposal_id)
            replay = self._find_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=proposal.session_id,
                source_type="user",
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_payload_hash)
                replayed_id = int(self._from_json(self._row_value(replay, "response_json"))["proposal_id"])
                return self._get_proposal_with_conn(conn, owner_user_id, replayed_id)

            cursor = conn.execute(
                """
                UPDATE rpg_session_proposals
                SET status = 'rejected', rejected_at = ?, review_notes = COALESCE(?, review_notes)
                WHERE id = ? AND owner_user_id = ? AND status = 'pending'
                """,
                (now, review_notes, proposal.id, owner_user_id),
            )
            if cursor.rowcount != 1:
                raise RPGConflictError("proposal_not_pending")
            self._insert_idempotency_record(
                conn,
                owner_user_id=owner_user_id,
                session_id=proposal.session_id,
                source_type="user",
                operation_scope=operation_scope,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                event_ids=[],
                response={"proposal_id": proposal_id},
                created_at=now,
            )
            return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

    def mark_proposal_conflicted(self, owner_user_id: int, proposal_id: int) -> RPGProposalRecord:
        with self.db.transaction() as conn:
            proposal = self._get_proposal_with_conn(conn, owner_user_id, proposal_id)
            if proposal.status == "pending":
                conn.execute(
                    """
                    UPDATE rpg_session_proposals
                    SET status = 'conflicted'
                    WHERE id = ? AND owner_user_id = ? AND status = 'pending'
                    """,
                    (proposal_id, owner_user_id),
                )
            return self._get_proposal_with_conn(conn, owner_user_id, proposal_id)

    def resolve_roll_once(
        self, owner_user_id: int, session_id: int, source_type: str, idempotency_key: str,
        request_hash: str, expected_sequence: int, resolve: Callable[[RPGSession], dict[str, Any]],
    ) -> dict[str, Any]:
        """Hold the write transaction from retry lookup through roll, event and receipt."""
        self._validate_source_type(source_type)
        scope = f"session:{session_id}:roll"
        with self.db.transaction() as conn:
            # A second checkout must wait for the first receipt to commit before
            # looking it up, including rolls that only create a pending proposal.
            session, campaign_status = self._lock_gameplay_session(conn, owner_user_id, session_id)
            replay = self._find_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id,
                source_type=source_type, operation_scope=scope, idempotency_key=idempotency_key,
            )
            if replay is not None:
                self._ensure_replay_hash(replay, request_hash)
                response = self._from_json(self._row_value(replay, "response_json"))
                if not isinstance(response, dict):
                    raise RPGError("invalid_roll_receipt")
                return response
            self._require_active(session, campaign_status)
            if session.last_event_sequence != expected_sequence:
                raise RPGConflictError("stale_event_sequence")
            result = resolve(session)
            self._insert_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id,
                source_type=source_type, operation_scope=scope, idempotency_key=idempotency_key,
                request_payload_hash=request_hash, response=result, created_at=self._now(),
                event_ids=[result["event_id"]] if result["event_id"] is not None else [],
            )
            return result

    def committed_user_events(
        self, owner_user_id: int, session_id: int, idempotency_key: str,
    ) -> list[RPGSessionEvent] | None:
        """Read an owner write receipt before resolving mutable command inputs."""
        with self.db.transaction() as conn:
            receipt = self._find_idempotency_record(
                conn, owner_user_id=owner_user_id, session_id=session_id, source_type="user",
                operation_scope=f"session:{session_id}:events", idempotency_key=idempotency_key,
            )
            if receipt is None:
                return None
            ids = self._from_json(self._row_value(receipt, "event_ids_json"))
            return self._events_by_ids(conn, owner_user_id, [int(event_id) for event_id in ids])

    def commit_events_and_snapshot(
        self,
        owner_user_id: int,
        session_id: int,
        expected_last_event_sequence: int,
        base_snapshot_version: int,
        events: list[dict[str, Any]],
        snapshot: dict[str, Any] | Callable[[], dict[str, Any]],
        diagnostics: dict[str, Any],
        idempotency_key: str,
        request_payload_hash: str,
        adapter_key: str,
        adapter_version: str,
        proposal_id: int | None,
        proposal_review_notes: str | None = None,
    ) -> CommitEventsResult:
        if not events:
            raise RPGConflictError("events_required")
        source_type = self._event_source_type(events)
        operation_scope = f"proposal:{proposal_id}:apply" if proposal_id is not None else f"session:{session_id}:events"
        now = self._now()
        try:
            with self.db.transaction() as conn:
                replay = self._find_idempotency_record(
                    conn,
                    owner_user_id=owner_user_id,
                    session_id=session_id,
                    source_type=source_type,
                    operation_scope=operation_scope,
                    idempotency_key=idempotency_key,
                )
                if replay is not None:
                    self._ensure_replay_hash(replay, request_payload_hash)
                    event_ids = self._from_json(self._row_value(replay, "event_ids_json"))
                    return CommitEventsResult(
                        events=self._events_by_ids(conn, owner_user_id, [int(event_id) for event_id in event_ids]),
                        replayed=True,
                    )

                session = self._active_session(conn, owner_user_id, session_id)
                if session.last_event_sequence != expected_last_event_sequence:
                    raise RPGConflictError("stale_event_sequence")
                if session.current_snapshot_version != base_snapshot_version:
                    raise RPGConflictError("stale_snapshot_version")

                # Retry receipts and cursor checks must precede stateful reduction.
                if callable(snapshot):
                    snapshot = snapshot()
                event_ids: list[int] = []
                for offset, event in enumerate(events):
                    event_source_type = event["source_type"]
                    self._validate_source_type(event_source_type)
                    event_id = self._insert_with_id(
                        conn,
                        """
                        INSERT INTO rpg_session_events (
                            session_id, owner_user_id, sequence_number, event_type, event_payload_json,
                            source_type, source_actor_id, source_label, operation_id,
                            event_schema_version, adapter_key, adapter_version, proposal_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            owner_user_id,
                            expected_last_event_sequence + offset + 1,
                            event["event_type"],
                            self._to_json(event["event_payload"]),
                            event_source_type,
                            event.get("source_actor_id"),
                            event.get("source_label"),
                            event.get("event_schema_version", RPG_EVENT_SCHEMA_VERSION),
                            adapter_key,
                            adapter_version,
                            proposal_id,
                            now,
                        ),
                    )
                    event_ids.append(event_id)

                next_sequence = expected_last_event_sequence + len(events)
                next_snapshot_version = base_snapshot_version + 1
                conn.execute(
                    """
                    INSERT INTO rpg_session_snapshots (
                        session_id, owner_user_id, snapshot_version, last_event_sequence,
                        reducer_version, snapshot_schema_version, snapshot_json, diagnostics_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        owner_user_id,
                        next_snapshot_version,
                        next_sequence,
                        RPG_REDUCER_VERSION,
                        RPG_SNAPSHOT_SCHEMA_VERSION,
                        self._to_json(snapshot),
                        self._to_json({**diagnostics, "linked_chat_id_at_checkpoint": session.linked_chat_id}),
                        now,
                    ),
                )
                update_cursor = conn.execute(
                    """
                    UPDATE rpg_sessions
                    SET last_event_sequence = ?, current_snapshot_version = ?,
                        version = version + 1, updated_at = ?
                    WHERE id = ? AND owner_user_id = ?
                      AND last_event_sequence = ? AND current_snapshot_version = ?
                    """,
                    (
                        next_sequence,
                        next_snapshot_version,
                        now,
                        session_id,
                        owner_user_id,
                        expected_last_event_sequence,
                        base_snapshot_version,
                    ),
                )
                if update_cursor.rowcount != 1:
                    raise RPGConflictError("stale_session_cursor")
                if proposal_id is not None:
                    proposal_cursor = conn.execute(
                        """
                        UPDATE rpg_session_proposals
                        SET status = 'applied', applied_at = ?, review_notes = COALESCE(?, review_notes)
                        WHERE id = ? AND owner_user_id = ? AND session_id = ? AND status = 'pending'
                        """,
                        (now, proposal_review_notes, proposal_id, owner_user_id, session_id),
                    )
                    if proposal_cursor.rowcount != 1:
                        raise RPGConflictError("proposal_not_pending")

                operation_id = self._insert_idempotency_record(
                    conn,
                    owner_user_id=owner_user_id,
                    session_id=session_id,
                    source_type=source_type,
                    operation_scope=operation_scope,
                    idempotency_key=idempotency_key,
                    request_payload_hash=request_payload_hash,
                    event_ids=event_ids,
                    response={"event_ids": event_ids},
                    created_at=now,
                )
                self._set_event_operation_id(conn, operation_id, event_ids)
                return CommitEventsResult(
                    events=self._events_by_ids(conn, owner_user_id, event_ids),
                    replayed=False,
                )
        except (sqlite3.IntegrityError, UniqueConstraintError) as exc:
            raise RPGConflictError("rpg_event_append_conflict") from exc

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _to_json(value: Any) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _from_json(value: str | None, default: Any = None) -> Any:
        if value is None:
            return default
        return json.loads(value)

    @staticmethod
    def _parse_datetime(value: str) -> datetime:
        return datetime.fromisoformat(value)

    @classmethod
    def _parse_optional_datetime(cls, value: str | None) -> datetime | None:
        if value is None:
            return None
        return cls._parse_datetime(value)

    @staticmethod
    def _row_value(row: Any, key: str) -> Any:
        if isinstance(row, dict):
            return row[key]
        return row[key]

    @classmethod
    def _campaign_from_row(cls, row: Any) -> RPGCampaign:
        return RPGCampaign(
            id=int(cls._row_value(row, "id")),
            owner_user_id=int(cls._row_value(row, "owner_user_id")),
            title=str(cls._row_value(row, "title")),
            description=cls._row_value(row, "description"),
            default_adapter_key=str(cls._row_value(row, "default_adapter_key")),
            default_adapter_version=str(cls._row_value(row, "default_adapter_version")),
            settings=cls._from_json(cls._row_value(row, "settings_json"), {}),
            linked_rules_pack_refs=cls._from_json(cls._row_value(row, "linked_rules_pack_refs_json"), []),
            version=int(cls._row_value(row, "version")),
            status=str(cls._row_value(row, "status")),
            created_at=cls._parse_datetime(str(cls._row_value(row, "created_at"))),
            updated_at=cls._parse_datetime(str(cls._row_value(row, "updated_at"))),
        )

    @classmethod
    def _session_from_row(cls, row: Any) -> RPGSession:
        link = cls._row_value(row, "linked_chat_id")
        return RPGSession(
            id=int(cls._row_value(row, "id")),
            campaign_id=int(cls._row_value(row, "campaign_id")),
            owner_user_id=int(cls._row_value(row, "owner_user_id")),
            title=str(cls._row_value(row, "title")),
            status=str(cls._row_value(row, "status")),
            adapter_key=str(cls._row_value(row, "adapter_key")),
            adapter_version=str(cls._row_value(row, "adapter_version")),
            authority_settings=cls._from_json(cls._row_value(row, "authority_settings_json"), {}),
            linked_chat_id=link.removeprefix("chat:") if isinstance(link, str) else link,
            active_rules_pack_refs=cls._from_json(cls._row_value(row, "active_rules_pack_refs_json"), []),
            current_snapshot_version=int(cls._row_value(row, "current_snapshot_version")),
            last_event_sequence=int(cls._row_value(row, "last_event_sequence")),
            version=int(cls._row_value(row, "version")),
            created_at=cls._parse_datetime(str(cls._row_value(row, "created_at"))),
            updated_at=cls._parse_datetime(str(cls._row_value(row, "updated_at"))),
        )

    @classmethod
    def _event_from_row(cls, row: Any) -> RPGSessionEvent:
        return RPGSessionEvent(
            id=int(cls._row_value(row, "id")),
            session_id=int(cls._row_value(row, "session_id")),
            owner_user_id=int(cls._row_value(row, "owner_user_id")),
            sequence_number=int(cls._row_value(row, "sequence_number")),
            event_type=str(cls._row_value(row, "event_type")),
            event_payload=cls._from_json(cls._row_value(row, "event_payload_json"), {}),
            source_type=cast(RPGSourceType, cls._row_value(row, "source_type")),
            source_actor_id=cls._row_value(row, "source_actor_id"),
            source_label=cls._row_value(row, "source_label"),
            operation_id=cls._row_value(row, "operation_id"),
            event_schema_version=str(cls._row_value(row, "event_schema_version")),
            adapter_key=str(cls._row_value(row, "adapter_key")),
            adapter_version=str(cls._row_value(row, "adapter_version")),
            proposal_id=cls._row_value(row, "proposal_id"),
            created_at=cls._parse_datetime(str(cls._row_value(row, "created_at"))),
        )

    @classmethod
    def _snapshot_from_row(cls, row: Any) -> RPGSnapshotRecord:
        return RPGSnapshotRecord(
            id=int(cls._row_value(row, "id")),
            session_id=int(cls._row_value(row, "session_id")),
            owner_user_id=int(cls._row_value(row, "owner_user_id")),
            snapshot_version=int(cls._row_value(row, "snapshot_version")),
            last_event_sequence=int(cls._row_value(row, "last_event_sequence")),
            reducer_version=str(cls._row_value(row, "reducer_version")),
            snapshot_schema_version=str(cls._row_value(row, "snapshot_schema_version")),
            snapshot_json=cls._from_json(cls._row_value(row, "snapshot_json"), {}),
            diagnostics_json=cls._from_json(cls._row_value(row, "diagnostics_json"), {}),
            created_at=cls._parse_datetime(str(cls._row_value(row, "created_at"))),
        )

    @classmethod
    def _proposal_from_row(cls, row: Any) -> RPGProposalRecord:
        return RPGProposalRecord(
            id=int(cls._row_value(row, "id")),
            session_id=int(cls._row_value(row, "session_id")),
            owner_user_id=int(cls._row_value(row, "owner_user_id")),
            base_event_sequence=int(cls._row_value(row, "base_event_sequence")),
            base_snapshot_version=int(cls._row_value(row, "base_snapshot_version")),
            proposed_events=cls._from_json(cls._row_value(row, "proposed_events_json"), []),
            patch=cls._from_json(cls._row_value(row, "patch_json"), None),
            rationale=cls._row_value(row, "rationale"),
            confidence=cls._row_value(row, "confidence"),
            source_type=str(cls._row_value(row, "source_type")),
            source_actor_id=cls._row_value(row, "source_actor_id"),
            model_metadata=cls._from_json(cls._row_value(row, "model_metadata_json"), {}),
            status=str(cls._row_value(row, "status")),
            review_notes=cls._row_value(row, "review_notes"),
            created_at=cls._parse_datetime(str(cls._row_value(row, "created_at"))),
            applied_at=cls._parse_optional_datetime(cls._row_value(row, "applied_at")),
            rejected_at=cls._parse_optional_datetime(cls._row_value(row, "rejected_at")),
        )

    def _get_campaign_with_conn(self, conn: Any, owner_user_id: int, campaign_id: int) -> RPGCampaign:
        row = conn.execute(
            """
            SELECT *
            FROM rpg_campaigns
            WHERE id = ? AND owner_user_id = ?
            """,
            (campaign_id, owner_user_id),
        ).fetchone()
        if row is None:
            raise RPGNotFoundError("rpg_campaign_not_found")
        return self._campaign_from_row(row)

    def _lock_gameplay_session(self, conn: Any, owner_user_id: int, session_id: int) -> tuple[RPGSession, str]:
        """Lock campaign before session, matching party_write, until the transaction ends."""
        postgres = self.db.backend_type == BackendType.POSTGRESQL
        campaign_sql = """
            SELECT status FROM rpg_campaigns
            WHERE owner_user_id = ? AND id = (
                SELECT campaign_id FROM rpg_sessions WHERE id = ? AND owner_user_id = ?
            )
        """
        session_sql = "SELECT * FROM rpg_sessions WHERE id = ? AND owner_user_id = ?"
        if postgres:
            campaign_sql += " FOR SHARE"
            session_sql += " FOR UPDATE"
        campaign = conn.execute(campaign_sql, (owner_user_id, session_id, owner_user_id)).fetchone()
        session = conn.execute(session_sql, (session_id, owner_user_id)).fetchone()
        if campaign is None or session is None:
            raise RPGNotFoundError("rpg_session_not_found")
        return self._session_from_row(session), str(self._row_value(campaign, "status"))

    def _active_session(self, conn: Any, owner_user_id: int, session_id: int) -> RPGSession:
        """Admit new gameplay only while both records are active. Receipts survive archival."""
        session, campaign_status = self._lock_gameplay_session(conn, owner_user_id, session_id)
        self._require_active(session, campaign_status)
        return session

    @staticmethod
    def _require_active(session: RPGSession, campaign_status: str) -> None:
        """Reject fresh writes without invalidating previously accepted receipts."""
        if campaign_status != "active" or session.status != "active":
            raise RPGConflictError("inactive_session")

    def _get_session_with_conn(self, conn: Any, owner_user_id: int, session_id: int) -> RPGSession:
        row = conn.execute(
            """
            SELECT *
            FROM rpg_sessions
            WHERE id = ? AND owner_user_id = ?
            """,
            (session_id, owner_user_id),
        ).fetchone()
        if row is None:
            raise RPGNotFoundError("rpg_session_not_found")
        return self._session_from_row(row)

    def _get_event_with_conn(self, conn: Any, owner_user_id: int, event_id: int) -> RPGSessionEvent:
        row = conn.execute(
            """
            SELECT *
            FROM rpg_session_events
            WHERE id = ? AND owner_user_id = ?
            """,
            (event_id, owner_user_id),
        ).fetchone()
        if row is None:
            raise RPGNotFoundError("rpg_event_not_found")
        return self._event_from_row(row)

    def _get_proposal_with_conn(self, conn: Any, owner_user_id: int, proposal_id: int) -> RPGProposalRecord:
        row = conn.execute(
            """
            SELECT *
            FROM rpg_session_proposals
            WHERE id = ? AND owner_user_id = ?
            """,
            (proposal_id, owner_user_id),
        ).fetchone()
        if row is None:
            raise RPGNotFoundError("rpg_proposal_not_found")
        return self._proposal_from_row(row)

    def _snapshot_by_version_with_conn(
        self, conn: Any, owner_user_id: int, session_id: int, snapshot_version: int
    ) -> RPGSnapshotRecord:
        row = conn.execute(
            "SELECT * FROM rpg_session_snapshots WHERE owner_user_id = ? AND session_id = ? AND snapshot_version = ?",
            (owner_user_id, session_id, snapshot_version),
        ).fetchone()
        if row is None:
            raise RPGNotFoundError("snapshot_not_found")
        return self._snapshot_from_row(row)

    def _events_by_ids(self, conn: Any, owner_user_id: int, event_ids: list[int]) -> list[RPGSessionEvent]:
        return [self._get_event_with_conn(conn, owner_user_id, event_id) for event_id in event_ids]

    def _rules_pack_ref_replacement_result_from_response(
        self,
        row: Any,
        *,
        replayed: bool,
    ) -> RulesPackRefReplacementResult:
        response = self._from_json(self._row_value(row, "response_json"), {})
        stored_refs = response.get("refs", [])
        refs: list[RulesPackRef] = []
        if isinstance(stored_refs, list):
            refs = [rules_pack_ref_from_dict(ref) for ref in stored_refs if isinstance(ref, dict)]
        return RulesPackRefReplacementResult(
            refs=refs,
            version=int(response.get("version", 0)),
            replayed=replayed,
        )

    def _find_idempotency_record(
        self,
        conn: Any,
        *,
        owner_user_id: int,
        session_id: int | None,
        source_type: str,
        operation_scope: str,
        idempotency_key: str,
    ) -> Any | None:
        if session_id is None:
            return conn.execute(
                """
                SELECT *
                FROM rpg_idempotency_records
                WHERE owner_user_id = ?
                  AND source_type = ?
                  AND operation_scope = ?
                  AND idempotency_key = ?
                """,
                (owner_user_id, source_type, operation_scope, idempotency_key),
            ).fetchone()
        return conn.execute(
            """
            SELECT *
            FROM rpg_idempotency_records
            WHERE owner_user_id = ?
              AND source_type = ?
              AND operation_scope = ?
              AND idempotency_key = ?
              AND session_id = ?
            """,
            (owner_user_id, source_type, operation_scope, idempotency_key, session_id),
        ).fetchone()

    def _insert_idempotency_record(
        self,
        conn: Any,
        *,
        owner_user_id: int,
        session_id: int | None,
        source_type: str,
        operation_scope: str,
        idempotency_key: str,
        request_payload_hash: str,
        event_ids: list[int],
        response: dict[str, Any],
        created_at: str,
    ) -> int:
        return self._insert_with_id(
            conn,
            """
            INSERT INTO rpg_idempotency_records (
                owner_user_id, session_id, source_type, operation_scope, idempotency_key,
                request_payload_hash, event_ids_json, response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                owner_user_id,
                session_id,
                source_type,
                operation_scope,
                idempotency_key,
                request_payload_hash,
                self._to_json(event_ids),
                self._to_json(response),
                created_at,
            ),
        )

    @staticmethod
    def _ensure_replay_hash(row: Any, request_payload_hash: str) -> None:
        row_hash = row["request_payload_hash"] if isinstance(row, dict) else row["request_payload_hash"]
        if row_hash != request_payload_hash:
            raise RPGConflictError("idempotency_key_conflict")

    def _set_event_operation_id(self, conn: Any, operation_id: int, event_ids: list[int]) -> None:
        for event_id in event_ids:
            conn.execute(
                "UPDATE rpg_session_events SET operation_id = ? WHERE id = ?",
                (operation_id, event_id),
            )

    @staticmethod
    def _validate_source_type(source_type: str) -> None:
        if source_type not in RPG_SOURCE_TYPES:
            raise RPGValidationError("invalid_source_type")

    def _event_source_type(self, events: list[dict[str, Any]]) -> str:
        source_type = str(events[0]["source_type"])
        self._validate_source_type(source_type)
        for event in events[1:]:
            if event["source_type"] != source_type:
                raise RPGConflictError("mixed_event_sources")
        return source_type
