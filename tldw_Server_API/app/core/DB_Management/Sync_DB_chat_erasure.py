"""Sync's transaction-local original chat copy fence and residual inventory."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError
from tldw_Server_API.app.core.Sync_Contracts.errors import SyncStoreError

from .backends.base import BackendType
from .chacha.chat_copy_authority import ChatCopyAuthority
from .chacha.native_ownership_types import NativeAdmission, decode_native_admission, encode_native_admission

if TYPE_CHECKING:
    from .Sync_DB import SyncDatabase

CHAT_COPY_ERASED = "native_owner_sync_copy_erased"
CHAT_COPY_DOMAINS = frozenset({"chat.conversation", "chat.message"})
ChatCopyOriginal = ChatCopyAuthority | NativeAdmission
_FENCE_MIGRATION = "chat_original_admission_copy_fence_v1"
_RESIDUAL_COLUMNS = {
    "sync_datasets": {"dataset_id", "owner_user_id"},
    "sync_envelopes": {
        "server_sequence",
        "dataset_id",
        "domain",
        "entity_id",
        "client_envelope_id",
        "status",
        "apply_status",
        "apply_error_code",
        "apply_error_message",
        "payload_json",
        "payload_clear_json",
        "payload_ciphertext",
        "payload_hash",
        "payload_size_bytes",
        "base_object_hash",
        "routing_metadata_json",
        "encryption_metadata_json",
        "dependency_json",
        "base_version",
        "entity_version",
        "parent_id",
    },
    "sync_conflicts": {
        "conflict_id",
        "dataset_id",
        "domain",
        "server_sequence",
        "local_envelope_id",
        "metadata_json",
        "resolution_notes",
        "status",
        "resolution_action",
        "base_envelope_id",
        "remote_envelope_id",
    },
    "sync_conversation_keyword_intents": {"dataset_id", "group_id", "intent_json"},
    "sync_object_state": {"dataset_id", "domain", "object_id", "latest_server_cursor"},
    "sync_current_heads": {"dataset_id", "domain", "object_id", "latest_server_cursor"},
    "sync_materialization_locks": {"dataset_id", "domain", "object_id", "updated_at"},
}
_ERROR_REASONS = frozenset(
    {
        "admission_closed",
        "admission_required",
        "authority_invalid",
        "authority_mismatch",
        "authority_required",
        "copy_catalog_invalid",
        "copy_epoch_stale",
        "copy_erased",
        "copy_fence_closed",
        "copy_limit_invalid",
        "copy_payloads_remaining",
        "copy_store_unavailable",
        "copy_transition_stale",
        "epoch_stale",
        "h4_copy_store_unqualified",
        "namespace_stale",
    }
)


class SyncChatAuthorityError(SyncStoreError, TransactionPassthroughError):
    """A bounded refusal from a copy authority or erasure transition."""

    def __init__(self, reason: str) -> None:
        if reason not in _ERROR_REASONS:
            reason = "authority_invalid"
        self.error_code = f"native_owner_sync_{reason}"
        super().__init__(self.error_code)


def _first(result: Any) -> dict[str, Any] | None:
    return result.rows[0] if result.rows else None


def is_chat_copy(domain: str, payload: Mapping[str, Any]) -> bool:
    """Identify chat history and conversation relationships in the shared journal."""
    return domain in CHAT_COPY_DOMAINS or (
        domain == "notes.keyword_link" and payload.get("subject_type") == "conversation"
    )


def encode_chat_subject(subject: FrozenChatSubject) -> str:
    """Serialize original server subject as a versioned internal field."""
    return json.dumps({"version": 1, **asdict(subject)}, sort_keys=True, separators=(",", ":"))


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_chat_subject_field")
        result[key] = value
    return result


def decode_chat_copy_authority(
    admission_json: str | None,
    subject_json: str | None,
    *,
    owner: str,
) -> ChatCopyAuthority:
    """Reject malformed or detached histories without inferring a replacement subject."""
    if admission_json is None or subject_json is None:
        raise SyncChatAuthorityError("authority_required")
    try:
        if type(subject_json) is not str or len(subject_json) > 8192:
            raise ValueError
        subject = json.loads(subject_json, object_pairs_hook=_unique_object)
        if type(subject) is not dict or type(subject.get("version")) is not int or subject.pop("version") != 1:
            raise ValueError
        return ChatCopyAuthority(
            FrozenChatSubject(**subject),
            decode_native_admission(admission_json, expected_client_id=owner),
        )
    except (TypeError, ValueError):
        raise SyncChatAuthorityError("authority_invalid") from None


class SyncChatCopyStore:
    """Store-local copy barrier sharing the backend and transactions of Sync."""

    def __init__(self, db: SyncDatabase) -> None:
        self.db = db
        self.backend = db.backend
        self.backend_type = db.backend_type
        self.execute = db.execute

    def require_residual_catalog(self, *, connection: Any, require_projection: bool = True) -> None:
        """Qualify actual inventory relations before reading, redacting or applying DDL."""
        if self.backend_type == BackendType.POSTGRESQL:
            rows = self.execute(
                """SELECT c.relname AS name,a.attname AS column
                     FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                     JOIN pg_attribute a ON a.attrelid=c.oid
                    WHERE n.nspname='public' AND c.relkind='r'
                      AND c.oid=to_regclass(c.relname) AND c.relname=ANY(CAST(? AS TEXT[]))
                      AND a.attnum>0 AND NOT a.attisdropped AND a.attgenerated=''""",
                (list(_RESIDUAL_COLUMNS),),
                connection=connection,
            ).rows
            found: dict[str, set[str]] = {}
            for row in rows:
                found.setdefault(row["name"], set()).add(row["column"])
        else:
            catalog = self.execute(
                "SELECT name,sql FROM main.sqlite_master WHERE type='table'",
                connection=connection,
            ).rows
            tables = {row["name"] for row in catalog if (row["sql"] or "").upper().startswith("CREATE TABLE")}
            shadow = self.execute("SELECT name FROM sqlite_temp_master", connection=connection).rows
            if any(row["name"].casefold() in _RESIDUAL_COLUMNS for row in shadow):
                raise SyncChatAuthorityError("copy_catalog_invalid")
            found = {
                name: {
                    row["name"]
                    for row in self.execute(f"PRAGMA main.table_xinfo({name})", connection=connection).rows  # nosec B608 - fixed table name
                    if not row["hidden"]
                }
                for name in _RESIDUAL_COLUMNS
                if name in tables
            }
        if any(
            columns - found.get(name, set())
            for name, columns in _RESIDUAL_COLUMNS.items()
            if require_projection or name not in {"sync_object_state", "sync_current_heads"}
        ):
            raise SyncChatAuthorityError("copy_catalog_invalid")

    def preflight_migration(self, *, existing_only: bool, connection: Any) -> None:
        """Refuse a missing inventory on recovery or after fence-aware deployment."""
        if existing_only or self.backend.table_exists("sync_owner_chat_copy_fences", connection=connection):
            self.require_residual_catalog(connection=connection, require_projection=existing_only)

    def _chat_fence_schema(self) -> str:
        """Return the fixed additive authority relation for this backend."""
        pg = self.backend_type == BackendType.POSTGRESQL
        integer = "BIGINT" if pg else "INTEGER"
        integer_checks = "" if pg else ", CHECK(typeof(user_id)='integer'), CHECK(typeof(closed_epoch)='integer')"
        namespace_check = (
            "owner_namespace_id ~ '^[0-9a-f]{32}$'"
            if pg
            else ("length(owner_namespace_id)=32 AND owner_namespace_id NOT GLOB '*[^0-9a-f]*'")
        )
        return f"""CREATE TABLE sync_owner_chat_copy_fences (
            user_pool_id TEXT NOT NULL,
            owner_namespace_id TEXT NOT NULL,
            user_id {integer} NOT NULL,
            client_id TEXT NOT NULL,
            closed_epoch {integer} NOT NULL DEFAULT 0,
            state TEXT NOT NULL DEFAULT 'open',
            PRIMARY KEY(user_pool_id,owner_namespace_id),
            UNIQUE(user_pool_id), UNIQUE(owner_namespace_id),
            CHECK(length(user_pool_id)>0 AND length(user_pool_id)<=128),
            CHECK(user_id>0), CHECK(client_id=CAST(user_id AS TEXT)),
            CHECK({namespace_check}), CHECK(closed_epoch>=0),
            CHECK(state IN ('open','closed')), CHECK(state='open' OR closed_epoch>0)
            {integer_checks}
        )"""

    @staticmethod
    def _chat_fence_identity_condition(*, postgres: bool) -> str:
        """Fixed immutable identity predicate, also verified from the catalog."""
        operator = "IS DISTINCT FROM" if postgres else "IS NOT"
        return " OR ".join(
            f"NEW.{name} {operator} OLD.{name}"
            for name in ("user_pool_id", "owner_namespace_id", "user_id", "client_id")
        )

    @staticmethod
    def _chat_fence_policy() -> str:
        """Exact original subject scope; no ambient numeric user authority."""
        return " AND ".join(
            f"{column}::text = current_setting('tldw.sync_chat_{setting}',true)"
            for column, setting in (
                ("user_pool_id", "pool_id"),
                ("owner_namespace_id", "namespace_id"),
                ("user_id", "user_id"),
                ("client_id", "client_id"),
            )
        )

    @staticmethod
    def _chat_catalog_sql(value: str) -> str:
        """Ignore formatting outside SQL quotes, preserving literals and grouping."""
        parts = re.split(r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")", value)
        return "".join(
            part if index % 2 else re.sub(r"\s+", "", part).lower() for index, part in enumerate(parts)
        ).rstrip(";")

    def migrate(self, *, connection: Any) -> None:
        """Install once, then verify rather than repair a partial/damaged authority."""
        pg = self.backend_type == BackendType.POSTGRESQL
        prior = _first(
            self.execute(
                "SELECT completed_at FROM sync_schema_migrations WHERE migration_id=?",
                (_FENCE_MIGRATION,),
                connection=connection,
            )
        )
        exists = self.backend.table_exists("sync_owner_chat_copy_fences", connection=connection)
        if exists != (prior is not None) or (prior is not None and not prior.get("completed_at")):
            raise SyncChatAuthorityError("copy_catalog_invalid")
        if prior is not None:
            self._verify_chat_copy_catalog(connection=connection)
        else:
            existing_columns = self.backend.get_table_info("sync_envelopes", connection=connection)
            if any(column["name"] in ("chat_admission_json", "chat_subject_json") for column in existing_columns):
                raise SyncChatAuthorityError("copy_catalog_invalid")
            self._ensure_chat_authority_columns(connection=connection)
            self.execute(self._chat_fence_schema(), connection=connection)
            condition = self._chat_fence_identity_condition(postgres=pg)
            if pg:
                self.execute(
                    f"""CREATE FUNCTION sync_chat_fence_identity_immutable() RETURNS TRIGGER AS $$
                    BEGIN IF {condition} THEN RAISE EXCEPTION 'native_owner_sync_authority_mismatch'; END IF;
                    RETURN NEW; END; $$ LANGUAGE plpgsql""",
                    connection=connection,
                )  # nosec B608 - fixed identity predicate
                self.execute(
                    "CREATE TRIGGER sync_chat_fence_identity_immutable BEFORE UPDATE ON sync_owner_chat_copy_fences FOR EACH ROW EXECUTE FUNCTION sync_chat_fence_identity_immutable()",
                    connection=connection,
                )
                self.execute("ALTER TABLE sync_owner_chat_copy_fences ENABLE ROW LEVEL SECURITY", connection=connection)
                self.execute("ALTER TABLE sync_owner_chat_copy_fences FORCE ROW LEVEL SECURITY", connection=connection)
                policy = self._chat_fence_policy()
                self.execute(
                    f"CREATE POLICY sync_chat_fence_subject ON sync_owner_chat_copy_fences FOR ALL USING ({policy}) WITH CHECK ({policy})",
                    connection=connection,
                )  # nosec B608 - fixed policy
            else:
                self.execute(
                    f"CREATE TRIGGER sync_chat_fence_identity_immutable BEFORE UPDATE ON sync_owner_chat_copy_fences WHEN {condition} BEGIN SELECT RAISE(ABORT,'native_owner_sync_authority_mismatch'); END",
                    connection=connection,
                )  # nosec B608 - fixed predicate
            self._verify_chat_copy_catalog(connection=connection)
        self.execute(
            "INSERT INTO sync_schema_migrations(migration_id,completed_at) VALUES (?,?) ON CONFLICT(migration_id) DO NOTHING",
            (_FENCE_MIGRATION, datetime.now(timezone.utc).isoformat()),
            connection=connection,
        )
        if prior is not None and prior.get("completed_at") is None:
            raise SyncChatAuthorityError("copy_catalog_invalid")

    def _verify_chat_copy_catalog(self, *, connection: Any) -> None:
        """Verify the actual resolved authority before each trusted local mutation."""
        fail = SyncChatAuthorityError("copy_catalog_invalid")
        pg = self.backend_type == BackendType.POSTGRESQL
        try:
            names = ("user_pool_id", "owner_namespace_id", "user_id", "client_id", "closed_epoch", "state")
            if not pg:
                shadow = self.execute(
                    "SELECT name FROM sqlite_temp_master WHERE lower(name) IN ('sync_owner_chat_copy_fences','sync_envelopes')",
                    connection=connection,
                )
                if shadow.rows:
                    raise fail
                row = _first(
                    self.execute(
                        "SELECT sql FROM sqlite_master WHERE type='table' AND name='sync_owner_chat_copy_fences'",
                        connection=connection,
                    )
                )
                if not row or self._chat_catalog_sql(row["sql"]) != self._chat_catalog_sql(self._chat_fence_schema()):
                    raise fail
                trigger = _first(
                    self.execute(
                        "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='sync_chat_fence_identity_immutable' AND tbl_name='sync_owner_chat_copy_fences'",
                        connection=connection,
                    )
                )
                expected = f"CREATE TRIGGER sync_chat_fence_identity_immutable BEFORE UPDATE ON sync_owner_chat_copy_fences WHEN {self._chat_fence_identity_condition(postgres=False)} BEGIN SELECT RAISE(ABORT,'native_owner_sync_authority_mismatch'); END"
                if not trigger or self._chat_catalog_sql(trigger["sql"]) != self._chat_catalog_sql(expected):
                    raise fail
                if self.execute("PRAGMA foreign_key_list(sync_owner_chat_copy_fences)", connection=connection).rows:
                    raise fail
            else:
                relation = _first(
                    self.execute(
                        """SELECT c.oid,c.relkind,c.relrowsecurity,c.relforcerowsecurity,
                    n.nspname,c.relowner=current_user::regrole AS owned,
                    EXISTS(SELECT 1 FROM aclexplode(COALESCE(c.relacl,acldefault('r',c.relowner))) a WHERE a.grantee=0) AS public_grant
                    FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                    WHERE c.oid=to_regclass('sync_owner_chat_copy_fences')""",
                        connection=connection,
                    )
                )
                if (
                    not relation
                    or relation["relkind"] != "r"
                    or relation["nspname"] != "public"
                    or not relation["relrowsecurity"]
                    or not relation["relforcerowsecurity"]
                    or not relation["owned"]
                    or relation["public_grant"]
                ):
                    raise fail
                columns = self.execute(
                    """SELECT attname,format_type(atttypid,atttypmod) AS type,attnotnull,attgenerated,attidentity,
                    pg_get_expr(d.adbin,d.adrelid) AS default_value
                    FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid=a.attrelid AND d.adnum=a.attnum
                    WHERE a.attrelid=? AND a.attnum>0 AND NOT a.attisdropped ORDER BY a.attnum""",
                    (relation["oid"],),
                    connection=connection,
                ).rows
                if [r["attname"] for r in columns] != list(names):
                    raise fail
                for column in columns:
                    if (
                        not column["attnotnull"]
                        or column["attgenerated"]
                        or column["attidentity"]
                        or column["type"] != ("bigint" if column["attname"] in ("user_id", "closed_epoch") else "text")
                    ):
                        raise fail
                    expected_default = {"closed_epoch": "0", "state": "'open'::text"}.get(column["attname"])
                    actual = column["default_value"]
                    if (self._chat_catalog_sql(actual) if actual is not None else None) != expected_default:
                        raise fail
                # PostgreSQL 18 additionally records NOT NULL in pg_constraint;
                # attnotnull above verifies these independently on every supported version.
                constraints = self.execute(
                    "SELECT pg_get_constraintdef(oid) AS definition FROM pg_constraint WHERE conrelid=? AND contype <> 'n'",
                    (relation["oid"],),
                    connection=connection,
                ).rows
                expected_constraints = [
                    "PRIMARY KEY (user_pool_id, owner_namespace_id)",
                    "UNIQUE (user_pool_id)",
                    "UNIQUE (owner_namespace_id)",
                    "CHECK (((length(user_pool_id) > 0) AND (length(user_pool_id) <= 128)))",
                    "CHECK ((user_id > 0))",
                    "CHECK ((client_id = (user_id)::text))",
                    "CHECK ((owner_namespace_id ~ '^[0-9a-f]{32}$'::text))",
                    "CHECK ((closed_epoch >= 0))",
                    "CHECK ((state = ANY (ARRAY['open'::text, 'closed'::text])))",
                    "CHECK (((state = 'open'::text) OR (closed_epoch > 0)))",
                ]
                if sorted(self._chat_catalog_sql(r["definition"]) for r in constraints) != sorted(
                    self._chat_catalog_sql(r) for r in expected_constraints
                ):
                    raise fail
                indexes = self.execute(
                    """SELECT i.indisvalid,i.indisready,i.indislive,i.indisunique,
                    i.indimmediate,i.indnatts,i.indnkeyatts,i.indkey::text AS keys,
                    i.indexprs IS NULL AS plain,i.indpred IS NULL AS complete
                    FROM pg_constraint c JOIN pg_index i ON i.indexrelid=c.conindid
                    WHERE c.conrelid=? AND c.contype IN ('p','u')""",
                    (relation["oid"],),
                    connection=connection,
                ).rows
                if (
                    len(indexes) != 3
                    or sorted(item["keys"] for item in indexes) != ["1", "1 2", "2"]
                    or any(
                        not all(
                            item[key]
                            for key in (
                                "indisvalid",
                                "indisready",
                                "indislive",
                                "indisunique",
                                "indimmediate",
                                "plain",
                                "complete",
                            )
                        )
                        or item["indnatts"] != item["indnkeyatts"]
                        for item in indexes
                    )
                ):
                    raise fail
                policies = self.execute(
                    "SELECT polname,polcmd,polpermissive,polroles::text AS roles,pg_get_expr(polqual,polrelid) AS qual,pg_get_expr(polwithcheck,polrelid) AS checked FROM pg_policy WHERE polrelid=?",
                    (relation["oid"],),
                    connection=connection,
                ).rows
                if len(policies) != 1:
                    raise fail
                policy = policies[0]
                expected_policy = (
                    "("
                    + " AND ".join(
                        f"({column} = current_setting('tldw.sync_chat_{setting}'::text, true))"
                        for column, setting in (
                            ("user_pool_id", "pool_id"),
                            ("owner_namespace_id", "namespace_id"),
                            ("(user_id)::text", "user_id"),
                            ("client_id", "client_id"),
                        )
                    )
                    + ")"
                )
                if (
                    policy["polname"] != "sync_chat_fence_subject"
                    or policy["polcmd"] != "*"
                    or not policy["polpermissive"]
                    or policy["roles"] != "{0}"
                    or self._chat_catalog_sql(policy["qual"]) != self._chat_catalog_sql(expected_policy)
                    or self._chat_catalog_sql(policy["checked"]) != self._chat_catalog_sql(expected_policy)
                ):
                    raise fail
                triggers = self.execute(
                    """SELECT t.tgname,t.tgenabled,t.tgtype,t.tgqual IS NULL AS unconditional,t.tgnargs,t.tgattr::text AS attributes,p.prosrc,p.prosecdef,p.proconfig,p.pronargs,p.proretset,p.prokind,
                    p.proowner=current_user::regrole AS owned,p.prorettype='trigger'::regtype AS returns_trigger,
                    n.nspname,l.lanname,pg_get_triggerdef(t.oid) AS definition
                    FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid
                    JOIN pg_namespace n ON n.oid=p.pronamespace JOIN pg_language l ON l.oid=p.prolang WHERE t.tgrelid=? AND NOT t.tgisinternal""",
                    (relation["oid"],),
                    connection=connection,
                ).rows
                expected_body = f"BEGIN IF {self._chat_fence_identity_condition(postgres=True)} THEN RAISE EXCEPTION 'native_owner_sync_authority_mismatch'; END IF; RETURN NEW; END;"
                if (
                    len(triggers) != 1
                    or triggers[0]["tgname"] != "sync_chat_fence_identity_immutable"
                    or triggers[0]["tgenabled"] != "O"
                    or triggers[0]["tgtype"] != 19
                    or triggers[0]["prosecdef"]
                    or not triggers[0]["unconditional"]
                    or triggers[0]["tgnargs"] != 0
                    or triggers[0]["attributes"] != ""
                    or not triggers[0]["owned"]
                    or triggers[0]["nspname"] != "public"
                    or triggers[0]["lanname"] != "plpgsql"
                    or triggers[0]["proconfig"] is not None
                    or triggers[0]["pronargs"] != 0
                    or triggers[0]["proretset"]
                    or triggers[0]["prokind"] != "f"
                    or not triggers[0]["returns_trigger"]
                    or self._chat_catalog_sql(triggers[0]["prosrc"]) != self._chat_catalog_sql(expected_body)
                ):
                    raise fail
            if pg:
                columns = self.execute(
                    """SELECT a.attname AS name,format_type(a.atttypid,a.atttypmod) AS type,
                    a.attnotnull,a.attgenerated,a.attidentity,d.adbin IS NOT NULL AS has_default,
                    n.nspname,c.relkind
                    FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                    JOIN pg_attribute a ON a.attrelid=c.oid
                    LEFT JOIN pg_attrdef d ON d.adrelid=c.oid AND d.adnum=a.attnum
                    WHERE c.oid=to_regclass('sync_envelopes') AND a.attnum>0 AND NOT a.attisdropped
                        AND a.attname IN ('chat_admission_json','chat_subject_json')""",
                    connection=connection,
                ).rows

                def valid(column: Mapping[str, Any]) -> bool:
                    return (
                        column["type"] == "text"
                        and not column["attnotnull"]
                        and not column["attgenerated"]
                        and not column["attidentity"]
                        and not column["has_default"]
                        and column["nspname"] == "public"
                        and column["relkind"] == "r"
                    )
            else:
                columns = self.execute("PRAGMA main.table_xinfo(sync_envelopes)", connection=connection).rows

                def valid(column: Mapping[str, Any]) -> bool:
                    return (
                        column["type"].upper() == "TEXT"
                        and not column["notnull"]
                        and column["dflt_value"] is None
                        and column["hidden"] == 0
                        and not column["pk"]
                    )

            for name in ("chat_admission_json", "chat_subject_json"):
                column = next((row for row in columns if row["name"] == name), None)
                if column is None or not valid(column):
                    raise fail
        except SyncChatAuthorityError:
            raise
        except Exception as exc:
            raise fail from exc

    @contextmanager
    def _chat_subject_context(self, subject: FrozenChatSubject, *, connection: Any) -> Iterator[None]:
        """Bind exact original subject locally and restore caller-owned SQL context."""
        if not isinstance(subject, FrozenChatSubject):
            raise SyncChatAuthorityError("authority_required")
        if self.backend_type != BackendType.POSTGRESQL:
            yield
            return
        settings = dict(
            zip(
                (
                    "tldw.sync_chat_pool_id",
                    "tldw.sync_chat_namespace_id",
                    "tldw.sync_chat_user_id",
                    "tldw.sync_chat_client_id",
                ),
                (subject.user_pool_id, subject.owner_namespace_id, str(subject.user_id), subject.client_id),
                strict=True,
            )
        )
        previous = {}
        for key, value in settings.items():
            previous[key] = _first(
                self.execute("SELECT current_setting(?,true) AS value", (key,), connection=connection)
            )["value"]
            self.execute("SELECT set_config(?,?,true)", (key, value), connection=connection)
        try:
            yield
        finally:
            # Restore only on a healthy transaction; an aborted transaction restores
            # SET LOCAL through its owner's rollback and must not mask the leaf error.
            raw = getattr(connection, "info", None)
            if getattr(getattr(raw, "transaction_status", None), "name", "") != "INERROR":
                for key, value in previous.items():
                    self.execute("SELECT set_config(?,?,true)", (key, value or ""), connection=connection)

    def _lock_chat_copy_fence(
        self, subject: FrozenChatSubject, *, connection: Any, create: bool
    ) -> dict[str, Any] | None:
        """Lock one exact permanent subject; hidden uniqueness collisions never retarget."""
        if create:
            self.execute(
                """INSERT INTO sync_owner_chat_copy_fences
                (user_pool_id,owner_namespace_id,user_id,client_id) VALUES (?,?,?,?) ON CONFLICT DO NOTHING""",
                (subject.user_pool_id, subject.owner_namespace_id, subject.user_id, subject.client_id),
                connection=connection,
            )
        suffix = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
        row = _first(
            self.execute(
                "SELECT * FROM sync_owner_chat_copy_fences WHERE user_pool_id=? AND owner_namespace_id=?" + suffix,  # nosec B608 - fixed lock suffix
                (subject.user_pool_id, subject.owner_namespace_id),
                connection=connection,
            )
        )
        if row is not None and (row["user_id"] != subject.user_id or row["client_id"] != subject.client_id):
            raise SyncChatAuthorityError("authority_mismatch")
        if create and row is None:
            raise SyncChatAuthorityError("authority_mismatch")
        return row

    def _ensure_chat_authority_columns(self, *, connection: Any) -> None:
        """Add nullable original fields without granting legacy envelopes authority."""
        columns = {row["name"] for row in self.backend.get_table_info("sync_envelopes", connection=connection)}
        for name in ("chat_admission_json", "chat_subject_json"):
            if name not in columns:
                self.execute(f"ALTER TABLE sync_envelopes ADD COLUMN {name} TEXT", connection=connection)  # nosec B608 - fixed names

    def _lock_owner(self, client_id: str, *, connection: Any) -> None:
        # Also serializes the pre-cutover legacy writer, which has no permanent subject.
        if self.backend_type == BackendType.POSTGRESQL:
            self.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
                (f"sync-chat-copy:{client_id}",),
                connection=connection,
            )

    def require_write(
        self,
        owner: str,
        authority: ChatCopyOriginal | None,
        *,
        connection: Any,
    ) -> tuple[str | None, str | None]:
        """Lock the local barrier and return server-only columns for this acceptance."""
        self._lock_owner(owner, connection=connection)
        self._verify_chat_copy_catalog(connection=connection)
        from_locator = False
        if isinstance(authority, NativeAdmission):
            if authority.client_id != owner:
                raise SyncChatAuthorityError("authority_mismatch")
            hint = self.execute(
                "SELECT dataset_id FROM sync_materialization_locks "
                "WHERE domain='__chat_copy_subject__' AND object_id=? LIMIT 2",
                (authority.owner_namespace_id,),
                connection=connection,
            ).rows
            if len(hint) > 1:
                raise SyncChatAuthorityError("authority_mismatch")
            if hint:
                try:
                    authority = ChatCopyAuthority(
                        FrozenChatSubject(int(owner), hint[0]["dataset_id"], owner, authority.owner_namespace_id),
                        authority,
                    )
                    from_locator = True
                except (TypeError, ValueError):
                    raise SyncChatAuthorityError("authority_invalid") from None
        if authority is None:
            if self._cutover_started(owner, connection=connection):
                raise SyncChatAuthorityError("authority_required")
            return None, None
        if isinstance(authority, NativeAdmission):
            if self._cutover_started(owner, connection=connection):
                raise SyncChatAuthorityError("authority_required")
            return encode_native_admission(authority), None
        if not isinstance(authority, ChatCopyAuthority) or authority.subject.client_id != owner:
            raise SyncChatAuthorityError("authority_mismatch")
        with self._chat_subject_context(authority.subject, connection=connection):
            row = self._lock_chat_copy_fence(authority.subject, connection=connection, create=not from_locator)
            if row is None:
                raise SyncChatAuthorityError("authority_mismatch")
            if row["state"] != "open":
                raise SyncChatAuthorityError("copy_fence_closed")
            if row["closed_epoch"] != authority.admission.epoch:
                raise SyncChatAuthorityError("copy_epoch_stale")
        self._record_fence_locator(authority.subject, connection=connection)
        return encode_native_admission(authority.admission), encode_chat_subject(authority.subject)

    def _cutover_started(self, owner: str, *, connection: Any) -> bool:
        return bool(
            self.execute(
                "SELECT 1 FROM sync_materialization_locks "
                "WHERE dataset_id=? AND domain='__chat_copy_cutover__' AND object_id='*'",
                (owner,),
                connection=connection,
            ).rows
        )

    def _record_fence_locator(self, subject: FrozenChatSubject, *, connection: Any) -> None:
        # A locator only. Every write still verifies the authoritative exact fence.
        self.execute(
            "INSERT INTO sync_materialization_locks(dataset_id,domain,object_id,updated_at) "
            "VALUES (?,'__chat_copy_subject__',?,?) ON CONFLICT DO NOTHING",
            (subject.user_pool_id, subject.owner_namespace_id, datetime.now(timezone.utc).isoformat()),
            connection=connection,
        )

    def _closed_row(self, subject: FrozenChatSubject, closed_epoch: int, *, connection: Any) -> None:
        row = self._lock_chat_copy_fence(subject, connection=connection, create=False)
        if row is None or row["closed_epoch"] != closed_epoch or row["state"] != "closed":
            raise SyncChatAuthorityError("copy_transition_stale")
        if not self._cutover_started(subject.client_id, connection=connection):
            raise SyncChatAuthorityError("copy_catalog_invalid")

    @contextmanager
    def _erasure_transaction(self, subject: FrozenChatSubject, closed_epoch: int) -> Iterator[Any]:
        if type(subject) is not FrozenChatSubject:
            raise SyncChatAuthorityError("authority_required")
        if type(closed_epoch) is not int or not 1 <= closed_epoch <= 2**63 - 1:
            raise SyncChatAuthorityError("copy_transition_stale")
        with self.backend.transaction() as connection:
            self.db.require_chat_copy_storage(connection=connection)
            self._lock_owner(subject.client_id, connection=connection)
            self.require_residual_catalog(connection=connection)
            self._verify_chat_copy_catalog(connection=connection)
            with self._chat_subject_context(subject, connection=connection):
                yield connection
                self.db.require_chat_copy_storage(connection=connection)

    def close(self, subject: FrozenChatSubject, closed_epoch: int) -> None:
        """Install or advance an exact closure without reviving an already reopened epoch."""
        with self._erasure_transaction(subject, closed_epoch) as connection:
            row = self._lock_chat_copy_fence(subject, connection=connection, create=True)
            if row["closed_epoch"] == closed_epoch:
                return
            if row["state"] != "open" or row["closed_epoch"] + 1 != closed_epoch:
                raise SyncChatAuthorityError("copy_transition_stale")
            self.execute(
                "UPDATE sync_owner_chat_copy_fences SET closed_epoch=?,state='closed' "
                "WHERE user_pool_id=? AND owner_namespace_id=?",
                (closed_epoch, subject.user_pool_id, subject.owner_namespace_id),
                connection=connection,
            )
            self.execute(
                "INSERT INTO sync_materialization_locks(dataset_id,domain,object_id,updated_at) "
                "VALUES (?,'__chat_copy_cutover__','*',?) ON CONFLICT DO NOTHING",
                (subject.client_id, datetime.now(timezone.utc).isoformat()),
                connection=connection,
            )
            self._record_fence_locator(subject, connection=connection)

    def reopen(self, subject: FrozenChatSubject, closed_epoch: int) -> None:
        """Reopen only the exact checked epoch and retain the legacy copy refusal."""
        with self._erasure_transaction(subject, closed_epoch) as connection:
            row = self._lock_chat_copy_fence(subject, connection=connection, create=False)
            if row is None or row["closed_epoch"] != closed_epoch:
                raise SyncChatAuthorityError("copy_transition_stale")
            if row["state"] == "open":
                return
            if not self._cutover_started(subject.client_id, connection=connection):
                raise SyncChatAuthorityError("copy_catalog_invalid")
            self._verify_inventory(subject, closed_epoch, connection=connection)
            self.execute(
                "UPDATE sync_owner_chat_copy_fences SET state='open' WHERE user_pool_id=? AND owner_namespace_id=?",
                (subject.user_pool_id, subject.owner_namespace_id),
                connection=connection,
            )

    def stored_authority(self, row: Mapping[str, Any], *, owner: str) -> ChatCopyOriginal | None:
        """Read the durable original only; legacy absence is preserved for cutover checks."""
        if row.get("status") == "erased":
            raise SyncChatAuthorityError("copy_erased")
        if row.get("chat_subject_json") is None:
            raw = row.get("chat_admission_json")
            if raw is None:
                return None
            try:
                return decode_native_admission(raw, expected_client_id=owner)
            except ValueError:
                raise SyncChatAuthorityError("authority_invalid") from None
        return decode_chat_copy_authority(row.get("chat_admission_json"), row.get("chat_subject_json"), owner=owner)

    def _owned(self, row: Mapping[str, Any], subject: FrozenChatSubject, closed_epoch: int) -> bool:
        owner = row.get("owner_user_id")
        if owner != subject.client_id:
            if owner is None or row.get("chat_subject_json") == encode_chat_subject(subject):
                raise SyncChatAuthorityError("authority_mismatch")
            return False
        if row.get("chat_subject_json") is None:
            try:
                admission = decode_native_admission(row.get("chat_admission_json"), expected_client_id=owner)
            except ValueError:
                raise SyncChatAuthorityError("authority_required") from None
            if admission.owner_namespace_id != subject.owner_namespace_id:
                return False
            if admission.epoch >= closed_epoch:
                raise SyncChatAuthorityError("copy_epoch_stale")
            return True
        authority = decode_chat_copy_authority(
            row.get("chat_admission_json"), row.get("chat_subject_json"), owner=owner
        )
        if authority.subject != subject:
            if (
                authority.subject.user_pool_id == subject.user_pool_id
                or authority.subject.owner_namespace_id == subject.owner_namespace_id
            ):
                raise SyncChatAuthorityError("authority_mismatch")
            return False
        if authority.admission.epoch >= closed_epoch:
            raise SyncChatAuthorityError("copy_epoch_stale")
        return True

    def _remaining_envelopes(
        self,
        subject: FrozenChatSubject,
        closed_epoch: int,
        *,
        connection: Any,
    ) -> Iterator[Mapping[str, Any]]:
        cursor = 0
        while True:
            rows = self.execute(
                """SELECT e.*,d.owner_user_id
                     FROM sync_envelopes e LEFT JOIN sync_datasets d ON d.dataset_id=e.dataset_id
                    WHERE e.server_sequence>? AND e.status!='erased'
                      AND (e.domain IN ('chat.conversation','chat.message','notes.keyword_link')
                           OR e.chat_subject_json IS NOT NULL OR e.chat_admission_json IS NOT NULL)
                      AND (d.owner_user_id=? OR d.owner_user_id IS NULL OR e.chat_subject_json=?)
                    ORDER BY e.server_sequence LIMIT 128""",
                (cursor, subject.client_id, encode_chat_subject(subject)),
                connection=connection,
            ).rows
            if not rows:
                return
            cursor = rows[-1]["server_sequence"]
            for row in rows:
                if row["domain"] == "notes.keyword_link" and not (
                    row.get("chat_subject_json") or row.get("chat_admission_json")
                ):
                    try:
                        if not is_chat_copy(row["domain"], json.loads(row["payload_json"])):
                            continue
                    except (AttributeError, TypeError, ValueError):
                        raise SyncChatAuthorityError("authority_invalid") from None
                if self._owned(row, subject, closed_epoch):
                    yield row

    def _remaining_intents(
        self,
        subject: FrozenChatSubject,
        closed_epoch: int,
        *,
        connection: Any,
    ) -> Iterator[Mapping[str, Any]]:
        # This server-only recovery table carried the original namespace before
        # Sync envelopes gained a subject field.
        last_dataset = last_group = ""
        while True:
            rows = self.execute(
                """SELECT i.*,d.owner_user_id FROM sync_conversation_keyword_intents i
                      LEFT JOIN sync_datasets d ON d.dataset_id=i.dataset_id
                     WHERE (d.owner_user_id=? OR d.owner_user_id IS NULL)
                       AND (i.dataset_id>? OR (i.dataset_id=? AND i.group_id>?))
                     ORDER BY i.dataset_id,i.group_id LIMIT 128""",
                (subject.client_id, last_dataset, last_dataset, last_group),
                connection=connection,
            ).rows
            if not rows:
                return
            last_dataset, last_group = rows[-1]["dataset_id"], rows[-1]["group_id"]
            for row in rows:
                if row["owner_user_id"] is None:
                    raise SyncChatAuthorityError("authority_required")
                try:
                    intent = json.loads(row["intent_json"], object_pairs_hook=_unique_object)
                    admission = decode_native_admission(intent["chat_admission"], expected_client_id=subject.client_id)
                except (KeyError, TypeError, ValueError):
                    raise SyncChatAuthorityError("authority_required") from None
                if admission.owner_namespace_id != subject.owner_namespace_id:
                    continue
                if admission.epoch >= closed_epoch:
                    raise SyncChatAuthorityError("copy_epoch_stale")
                yield row

    def _remaining_conflicts(
        self,
        subject: FrozenChatSubject,
        closed_epoch: int,
        *,
        connection: Any,
    ) -> Iterator[Mapping[str, Any]]:
        cursor = ""
        while True:
            rows = self.execute(
                """SELECT c.conflict_id,d.owner_user_id,e.chat_admission_json,e.chat_subject_json
                     FROM sync_conflicts c LEFT JOIN sync_datasets d ON d.dataset_id=c.dataset_id
                     LEFT JOIN sync_envelopes e
                       ON e.dataset_id=c.dataset_id AND e.client_envelope_id=c.local_envelope_id
                      AND e.server_sequence=c.server_sequence AND e.domain=c.domain
                    WHERE c.conflict_id>?
                      AND (c.domain IN ('chat.conversation','chat.message')
                           OR (c.domain='notes.keyword_link' AND e.server_sequence IS NULL)
                           OR e.chat_subject_json IS NOT NULL OR e.chat_admission_json IS NOT NULL)
                      AND (d.owner_user_id=? OR d.owner_user_id IS NULL OR e.chat_subject_json=?)
                      AND (c.metadata_json!='{}' OR c.resolution_notes IS NOT NULL)
                    ORDER BY c.conflict_id LIMIT 128""",
                (cursor, subject.client_id, encode_chat_subject(subject)),
                connection=connection,
            ).rows
            if not rows:
                return
            cursor = rows[-1]["conflict_id"]
            for row in rows:
                if self._owned(row, subject, closed_epoch):
                    yield row

    def redact(self, subject: FrozenChatSubject, closed_epoch: int, limit: int) -> int:
        """Erase a bounded batch while preserving accepted IDs as non-replay markers."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise SyncChatAuthorityError("copy_limit_invalid")
        with self._erasure_transaction(subject, closed_epoch) as connection:
            self._closed_row(subject, closed_epoch, connection=connection)
            count = 0
            for row in self._remaining_envelopes(subject, closed_epoch, connection=connection):
                self._erase_envelope(row, connection=connection)
                count += 1
                if count == limit:
                    return count
            for row in self._remaining_intents(subject, closed_epoch, connection=connection):
                self.execute(
                    "DELETE FROM sync_conversation_keyword_intents WHERE dataset_id=? AND group_id=?",
                    (row["dataset_id"], row["group_id"]),
                    connection=connection,
                )
                count += 1
                if count == limit:
                    return count
            for row in self._remaining_conflicts(subject, closed_epoch, connection=connection):
                self.execute(
                    """UPDATE sync_conflicts SET metadata_json='{}',resolution_notes=NULL,
                           status='resolved',resolution_action=COALESCE(resolution_action,'skip'),
                           base_envelope_id=NULL,remote_envelope_id=NULL WHERE conflict_id=?""",
                    (row["conflict_id"],),
                    connection=connection,
                )
                count += 1
                if count == limit:
                    return count
            return count

    def _erase_envelope(self, row: Mapping[str, Any], *, connection: Any) -> None:
        cursor = row["server_sequence"]
        for table in ("sync_object_state", "sync_current_heads"):
            self.execute(
                f"DELETE FROM {table} WHERE dataset_id=? AND domain=? AND object_id=? AND latest_server_cursor=?",  # nosec B608 - fixed table names
                (row["dataset_id"], row["domain"], row["entity_id"], cursor),
                connection=connection,
            )
        self.execute(
            """UPDATE sync_conflicts SET metadata_json='{}',resolution_notes=NULL,
                   status='resolved',resolution_action=COALESCE(resolution_action,'skip'),
                   base_envelope_id=NULL,remote_envelope_id=NULL
                 WHERE dataset_id=? AND domain=? AND server_sequence=? AND local_envelope_id=?""",
            (row["dataset_id"], row["domain"], cursor, row["client_envelope_id"]),
            connection=connection,
        )
        self.execute(
            """UPDATE sync_envelopes SET status='erased',apply_status='superseded',
                   apply_error_code=?,apply_error_message=NULL,payload_json='{}',payload_clear_json='{}',
                   payload_ciphertext=NULL,payload_hash=NULL,payload_size_bytes=NULL,base_object_hash=NULL,
                   routing_metadata_json='{}',encryption_metadata_json='{}',dependency_json='[]',
                   base_version=NULL,entity_version=NULL,parent_id=NULL
                 WHERE server_sequence=?""",
            (CHAT_COPY_ERASED, cursor),
            connection=connection,
        )

    def verify(self, subject: FrozenChatSubject, closed_epoch: int) -> None:
        """Require the exact closed fence and a fresh residual scan in one transaction."""
        with self._erasure_transaction(subject, closed_epoch) as connection:
            self._closed_row(subject, closed_epoch, connection=connection)
            self._verify_inventory(subject, closed_epoch, connection=connection)

    def _verify_inventory(self, subject: FrozenChatSubject, closed_epoch: int, *, connection: Any) -> None:
        for remaining in (self._remaining_envelopes, self._remaining_intents, self._remaining_conflicts):
            if next(remaining(subject, closed_epoch, connection=connection), None) is not None:
                raise SyncChatAuthorityError("copy_payloads_remaining")
