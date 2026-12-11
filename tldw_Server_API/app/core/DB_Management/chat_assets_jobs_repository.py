"""Transactional custody of the Jobs copies of chat-owned content."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Utils.jobs_operation_contracts import CreateJobCommand


class ChatJobsCopyError(ValueError, TransactionPassthroughError):
    """A bounded refusal to mutate or certify a Jobs chat copy."""


FENCED = "native_jobs_chat_copy_fenced"
LEASE_UNAVAILABLE = "native_jobs_chat_copy_lease_unavailable"
UNQUALIFIED = "native_jobs_chat_copy_unqualified"
EPOCH_CONFLICT = "native_jobs_chat_copy_epoch_conflict"
REMAINING = "native_jobs_chat_copy_remaining"
STORE_UNAVAILABLE = "native_jobs_chat_copy_store_unavailable"

CHAT_COPY_SCOPES = frozenset(
    {
        ("chat_macros", "chat_macro_run"),
        ("chatbooks", "import"),
        ("chatbooks", "openwebui_attachment_hydration"),
    }
)
CHAT_COPY_DOMAINS = frozenset(domain for domain, _ in CHAT_COPY_SCOPES)

_FENCES = """
CREATE TABLE IF NOT EXISTS job_chat_copy_fences (
    owner_user_id TEXT NOT NULL,
    user_pool_id TEXT NOT NULL UNIQUE,
    owner_namespace_id TEXT NOT NULL UNIQUE,
    epoch BIGINT NOT NULL CHECK (epoch >= 0),
    state TEXT NOT NULL CHECK (state IN ('open', 'closed')),
    PRIMARY KEY (owner_user_id, user_pool_id, owner_namespace_id)
)
"""

_IDENTITIES = """
CREATE TABLE IF NOT EXISTS job_chat_copy_identities (
    job_uuid TEXT PRIMARY KEY,
    job_id BIGINT UNIQUE,
    owner_user_id TEXT NOT NULL,
    user_pool_id TEXT NOT NULL,
    owner_namespace_id TEXT NOT NULL,
    epoch BIGINT NOT NULL CHECK (epoch >= 0),
    domain TEXT NOT NULL,
    queue TEXT NOT NULL,
    job_type TEXT NOT NULL,
    idempotency_key TEXT,
    FOREIGN KEY (owner_user_id, user_pool_id, owner_namespace_id)
        REFERENCES job_chat_copy_fences(owner_user_id, user_pool_id, owner_namespace_id),
    UNIQUE (domain, queue, job_type, owner_user_id, user_pool_id, owner_namespace_id, idempotency_key)
)
"""

_RETIRED_PARENTS = "job_chat_copy_retired_parents"
_SIDECAR_PARENTS = ("jobs", "jobs_archive", _RETIRED_PARENTS)

_RETAIN_SIDECAR_PARENT = """
    INSERT INTO job_chat_copy_retired_parents(uuid, id, owner_user_id, domain, queue, job_type)
    SELECT OLD.uuid, OLD.id, COALESCE(OLD.owner_user_id, ''), OLD.domain, OLD.queue, OLD.job_type
    WHERE OLD.uuid IS NOT NULL AND OLD.id IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM job_chat_copy_identities j WHERE j.job_uuid=OLD.uuid AND j.job_id=OLD.id)
      AND (
        EXISTS (
          SELECT 1 FROM job_attachments a WHERE a.job_uuid=OLD.uuid AND a.job_id=OLD.id
            AND (a.content_text IS NOT NULL OR a.url IS NOT NULL)
        )
        OR EXISTS (
          SELECT 1 FROM job_dependencies d WHERE d.depends_on_job_uuid=OLD.uuid
            AND d.depends_on_cancellation_reason IS NOT NULL
            AND d.depends_on_cancellation_reason NOT IN ('dependency_failed', 'pruned')
        )
      )
    ON CONFLICT DO NOTHING;
"""

# SQLite historically reuses deleted ROWIDs, so a retained delivery keeps its
# number reserved for cached writers and the numeric event outbox.
SQLITE_NEXT_COPY_SAFE_JOB_ID = """
CASE WHEN EXISTS (SELECT 1 FROM job_chat_copy_identities) THEN
  MAX(
    COALESCE((SELECT MAX(id) FROM jobs), 0),
    COALESCE((SELECT MAX(job_id) FROM job_chat_copy_identities), 0),
    COALESCE((SELECT MAX(id) FROM jobs_archive), 0),
    COALESCE((SELECT MAX(job_id) FROM job_events), 0)
  ) + 1
END
"""

_COPY_FIELDS = (
    "payload",
    "result",
    "error_message",
    "error_code",
    "last_error",
    "cancellation_reason",
    "progress_message",
    "failure_timeline",
    "failure_streak_code",
    "prepared_disposition_fingerprint",
    "no_attempt_recovery_fingerprint",
)


@dataclass(frozen=True)
class _CopyTable:
    table: str
    key: str
    fields: tuple[str, ...]
    job_uuid: str | None
    job_id: str
    has_status: bool = False

    def identity_match(self, alias: str, *, postgres: bool) -> str:
        """Match a copy to its server-owned delivery, without inspecting user JSON."""
        parts = [
            f"j.owner_user_id={alias}.owner_user_id",
            f"j.domain={alias}.domain",
            f"j.queue={alias}.queue",
            f"j.job_type={alias}.job_type",
            f"j.job_id={alias}.{self.job_id}",
        ]
        if self.job_uuid is not None:
            parts.append(f"j.job_uuid={alias}.{self.job_uuid}")
        if self.has_status:
            equality = "IS NOT DISTINCT FROM" if postgres else "IS"
            parts.append(f"j.idempotency_key {equality} {alias}.idempotency_key")
        return " AND ".join(parts)

    def content_predicate(self, alias: str) -> str:
        parts = [f"{alias}.{field} IS NOT NULL" for field in self.fields if field != "operation_scope"]
        if "operation_scope" in self.fields:
            parts.append(f"{alias}.operation_scope <> 'chat-erased'")
        if self.has_status:
            parts.append(f"{alias}.status IN ('queued','processing','quarantined')")
        return " OR ".join(parts)


_TABLES = (
    _CopyTable("jobs", "id", (*_COPY_FIELDS, "error_class", "error_stack"), "uuid", "id", True),
    _CopyTable(
        "jobs_archive",
        "archive_id",
        (*_COPY_FIELDS, "payload_compressed", "result_compressed"),
        "uuid",
        "id",
        True,
    ),
    _CopyTable("job_events", "id", ("attrs_json",), None, "job_id"),
    _CopyTable("job_idempotency_receipts", "receipt_id", ("operation_scope",), "job_uuid", "job_id"),
)

_SIDECARS = (
    (
        "job_attachments",
        "c.job_uuid",
        "j.job_id=c.job_id",
        "c.content_text IS NOT NULL OR c.url IS NOT NULL",
    ),
    (
        "job_dependencies",
        "c.depends_on_job_uuid",
        "TRUE",
        "c.depends_on_cancellation_reason IS NOT NULL "
        "AND c.depends_on_cancellation_reason NOT IN ('dependency_failed', 'pruned')",
    ),
)


def _managed_scope(alias: str) -> str:
    return " OR ".join(
        f"({alias}.domain='{domain}' AND {alias}.job_type='{job_type}')"
        for domain, job_type in sorted(CHAT_COPY_SCOPES)
    )


def _legacy_owner(alias: str) -> str:
    return f"({alias}.owner_user_id IS NULL OR TRIM({alias}.owner_user_id)='')"


def dependency_cancellation_reason_sql(alias: str) -> str:
    """Keep only the cancellation reason used by dependency reconciliation."""
    return (
        f"CASE WHEN ({_managed_scope(alias)}) AND {alias}.cancellation_reason <> 'dependency_failed' "
        f"THEN NULL ELSE {alias}.cancellation_reason END"
    )


def _guard_conditions(copy: _CopyTable, *, insert: bool, postgres: bool) -> str:
    """Check write/copy publication, including cached results and archive sidecars."""
    if insert:
        return "TRUE" if copy.has_status else copy.content_predicate("NEW")
    difference = "IS DISTINCT FROM" if postgres else "IS NOT"
    changes = [
        f"(NEW.{field} IS NOT NULL AND NEW.{field} {difference} OLD.{field})"
        for field in copy.fields
        if field != "operation_scope"
    ]
    if "operation_scope" in copy.fields:
        changes.append(
            f"(NEW.operation_scope <> 'chat-erased' AND NEW.operation_scope {difference} OLD.operation_scope)"
        )
    if copy.has_status:
        changes.append(f"(NEW.status IN ('queued','processing','quarantined') AND NEW.status {difference} OLD.status)")
    return " OR ".join(changes)


def _immutable_identity(copy: _CopyTable, *, postgres: bool) -> str:
    difference = "IS DISTINCT FROM" if postgres else "IS NOT"
    fields = {copy.job_id, copy.key, "owner_user_id", "domain", "queue", "job_type"}
    if copy.job_uuid is not None:
        fields.add(copy.job_uuid)
    if copy.has_status:
        fields.add("idempotency_key")
    return " OR ".join(f"NEW.{field} {difference} OLD.{field}" for field in sorted(fields))


def _write_is_fenced(copy: _CopyTable, alias: str, *, insert: bool, postgres: bool) -> str:
    match = copy.identity_match(alias, postgres=postgres)
    if insert and copy.table == "jobs":
        # Admission reserves the UUID in this transaction before the Jobs row allocates its id.
        match = match.replace("j.job_id=NEW.id", "j.job_id IS NULL")
    fence_join = """
        f.owner_user_id=j.owner_user_id
        AND f.user_pool_id=j.user_pool_id
        AND f.owner_namespace_id=j.owner_namespace_id
    """
    return (
        f"CASE WHEN EXISTS (SELECT 1 FROM job_chat_copy_identities j WHERE {match}) "  # nosec B608
        "THEN NOT EXISTS ("
        f"SELECT 1 FROM job_chat_copy_identities j JOIN job_chat_copy_fences f ON {fence_join} "
        f"WHERE {match} AND f.state='open' AND f.epoch=j.epoch"
        ") ELSE EXISTS (SELECT 1 FROM job_chat_copy_fences f "
        f"WHERE f.owner_user_id={alias}.owner_user_id AND f.epoch > 0) END"
    )


def managed_job_copy_eligible_sql(*, postgres: bool, allow_redacted: bool = False) -> str:
    """Build the selection guard so fenced Jobs do not starve other owners' work."""
    fenced = _write_is_fenced(_TABLES[0], "jobs", insert=False, postgres=postgres)
    scope = f"({_managed_scope('jobs')})"
    refusal = f"({_legacy_owner('jobs')} OR ({fenced}))"
    if allow_redacted:
        return f"(NOT {scope} OR NOT {refusal} OR NOT ({_TABLES[0].content_predicate('jobs')}))"
    return f"(NOT {scope} OR NOT {refusal})"


def ensure_chat_jobs_copy_schema(executor: Any, *, postgres: bool) -> None:
    """Install the same fenced write contract for both Jobs backends."""
    executor.execute(_FENCES)
    executor.execute(_IDENTITIES)
    executor.execute("""
        CREATE TABLE IF NOT EXISTS job_chat_copy_retired_parents (
            uuid TEXT NOT NULL, id BIGINT NOT NULL, owner_user_id TEXT NOT NULL,
            domain TEXT NOT NULL, queue TEXT NOT NULL, job_type TEXT NOT NULL,
            PRIMARY KEY (uuid, id, owner_user_id, domain, queue, job_type)
        )
    """)
    for table in _SIDECAR_PARENTS[:2]:
        name = f"retain_{table}_chat_copy_parent"
        if postgres:
            executor.execute(f"""
                CREATE OR REPLACE FUNCTION {name}() RETURNS TRIGGER
                LANGUAGE plpgsql AS $chat_copy_parent$
                BEGIN
                  {_RETAIN_SIDECAR_PARENT}
                  RETURN OLD;
                END;
                $chat_copy_parent$
            """)
            executor.execute(f"DROP TRIGGER IF EXISTS {name} ON {table}")
            executor.execute(f"""
                CREATE TRIGGER {name} BEFORE DELETE ON {table}
                FOR EACH ROW EXECUTE FUNCTION {name}()
            """)
        else:
            executor.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {name} BEFORE DELETE ON {table}
                FOR EACH ROW BEGIN
                  {_RETAIN_SIDECAR_PARENT}
                END
            """)
    for copy in _TABLES:
        executor.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{copy.table}_chat_copies "
            f"ON {copy.table}(owner_user_id, domain, job_type, {copy.key})"
        )
        new_managed = _managed_scope("NEW")
        immutable = _immutable_identity(copy, postgres=postgres)
        old_managed = _managed_scope("OLD")
        for event in ("insert", "update"):
            inserting = event == "insert"
            identity = f"({old_managed} OR {new_managed}) AND ({immutable})"
            changed = _guard_conditions(copy, insert=inserting, postgres=postgres)
            fenced = _write_is_fenced(copy, "NEW", insert=inserting, postgres=postgres)
            # Redacted terminal rows may move to the archive without recreating a content copy.
            if inserting and copy.table == "jobs_archive":
                changed = copy.content_predicate("NEW")
            condition = f"({new_managed}) AND ({changed})"
            rejected = f"({_legacy_owner('NEW')}) OR ({fenced})"
            name = f"guard_{copy.table}_chat_copy_{event}"
            if postgres:
                require_identity = (
                    ""
                    if inserting
                    else f"""
                    IF {identity} THEN RAISE EXCEPTION '{UNQUALIFIED}'; END IF;
                """
                )
                executor.execute(f"""
                    CREATE OR REPLACE FUNCTION {name}() RETURNS TRIGGER
                    LANGUAGE plpgsql AS $chat_copy$
                    BEGIN
                      {require_identity}
                      IF {condition} THEN
                        IF current_setting('transaction_isolation') <> 'read committed' THEN
                          RAISE EXCEPTION '{FENCED}';
                        END IF;
                        PERFORM pg_advisory_xact_lock_shared(
                            hashtextextended('jobs-chat-copy:' || NEW.owner_user_id, 0));
                        IF {rejected} THEN RAISE EXCEPTION '{FENCED}'; END IF;
                      END IF;
                      RETURN NEW;
                    END;
                    $chat_copy$
                """)
                executor.execute(f"DROP TRIGGER IF EXISTS {name} ON {copy.table}")
                executor.execute(f"""
                    CREATE TRIGGER {name} BEFORE {event.upper()} ON {copy.table}
                    FOR EACH ROW EXECUTE FUNCTION {name}()
                """)
            else:
                require_identity = (
                    ""
                    if inserting
                    else f"""
                    SELECT RAISE(ABORT, '{UNQUALIFIED}') WHERE {identity};
                """
                )
                executor.execute(f"""
                    CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event.upper()} ON {copy.table}
                    FOR EACH ROW BEGIN
                      {require_identity}
                      SELECT RAISE(ABORT, '{FENCED}') WHERE ({condition}) AND ({rejected});
                    END
                """)


def ensure_chat_jobs_copy_rls(executor: Any, *, admin_expr: str, owner_filter: str, domain_filter: str) -> None:
    """Scope the new authority to the existing Jobs owner and internal erasure roles."""
    scoped = f"({owner_filter} AND {domain_filter})"
    for table, predicate, actions in (
        ("job_chat_copy_fences", owner_filter, ("SELECT", "INSERT", "UPDATE")),
        ("job_chat_copy_identities", scoped, ("SELECT", "INSERT", "UPDATE")),
        (_RETIRED_PARENTS, scoped, ("SELECT", "INSERT")),
    ):
        executor.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        executor.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        for action in actions:
            policy = f"{table}_{action.lower()}"
            executor.execute(f"DROP POLICY IF EXISTS {policy} ON {table}")
            using = f"USING ({admin_expr} OR {predicate})" if action in {"SELECT", "UPDATE"} else ""
            check = f"WITH CHECK ({admin_expr} OR {predicate})" if action in {"INSERT", "UPDATE"} else ""
            if action == "UPDATE" and table == "job_chat_copy_fences":
                using = f"USING ({admin_expr})"
                check = f"WITH CHECK ({admin_expr})"
            executor.execute(f"CREATE POLICY {policy} ON {table} FOR {action} {using} {check}")


def require_chat_jobs_copy_schema(executor: Any, *, postgres: bool) -> None:
    """Decline to certify copies if any store or transactional writer guard is absent."""
    tables = (
        "job_chat_copy_fences",
        "job_chat_copy_identities",
        _RETIRED_PARENTS,
        *(copy.table for copy in _TABLES),
        *(table for table, *_ in _SIDECARS),
    )
    trigger_pairs = {
        (copy.table, f"guard_{copy.table}_chat_copy_{event}") for copy in _TABLES for event in ("insert", "update")
    }
    trigger_pairs.update((table, f"retain_{table}_chat_copy_parent") for table in _SIDECAR_PARENTS[:2])
    if postgres:
        found_tables = executor.execute(
            "SELECT relname AS name FROM pg_class "
            "WHERE relnamespace=current_schema()::regnamespace AND relkind='r' AND relname=ANY(%s)",
            (list(tables),),
        ).fetchall()
        found_triggers = executor.execute(
            """
            SELECT c.relname AS table_name, t.tgname AS name
            FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_proc p ON p.oid=t.tgfoid
            WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s)
              AND NOT t.tgisinternal AND t.tgenabled IN ('O','A')
              AND p.pronamespace=c.relnamespace AND p.proname=t.tgname
            """,
            (list(tables),),
        ).fetchall()
    else:
        found_tables = executor.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        found_triggers = executor.execute(
            "SELECT tbl_name AS table_name, name FROM sqlite_master WHERE type='trigger'",
        ).fetchall()
    if set(tables) - {row["name"] for row in found_tables} or trigger_pairs - {
        (row["table_name"], row["name"]) for row in found_triggers
    }:
        raise ChatJobsCopyError(STORE_UNAVAILABLE)


class ChatJobsCopyRepository:
    """Operate on the configured Jobs store using the caller's transaction."""

    def __init__(self, executor: Any, *, postgres: bool) -> None:
        self.executor = executor
        self.postgres = postgres
        self.marker = "%s" if postgres else "?"

    def _lock(self, owner: str, *, exclusive: bool = False) -> None:
        if self.postgres:
            statement = (
                "SELECT pg_advisory_xact_lock(hashtextextended('jobs-chat-copy:' || %s, 0))"
                if exclusive
                else "SELECT pg_advisory_xact_lock_shared(hashtextextended('jobs-chat-copy:' || %s, 0))"
            )
            self.executor.execute(statement, (owner,))

    @staticmethod
    def _owner(subject: FrozenChatSubject) -> tuple[str, str, str]:
        if not isinstance(subject, FrozenChatSubject):
            raise ChatJobsCopyError(UNQUALIFIED)
        return subject.client_id, subject.user_pool_id, subject.owner_namespace_id

    def _fence(self, subject: FrozenChatSubject) -> dict[str, Any] | None:
        marker = self.marker
        owner, pool, namespace = self._owner(subject)
        rows = self.executor.execute(
            "SELECT owner_user_id, user_pool_id, owner_namespace_id, epoch, state "
            f"FROM job_chat_copy_fences WHERE user_pool_id={marker} OR owner_namespace_id={marker} LIMIT 2",  # nosec B608
            (pool, namespace),
        ).fetchall()
        if not rows:
            return None
        if len(rows) != 1 or tuple(
            dict(rows[0])[key]
            for key in (
                "owner_user_id",
                "user_pool_id",
                "owner_namespace_id",
            )
        ) != (owner, pool, namespace):
            raise ChatJobsCopyError(UNQUALIFIED)
        return dict(rows[0])

    def _init_fence(self, subject: FrozenChatSubject) -> None:
        values = ", ".join((self.marker,) * 3)
        self.executor.execute(
            "INSERT INTO job_chat_copy_fences(owner_user_id, user_pool_id, owner_namespace_id, epoch, state) "
            f"VALUES ({values}, 0, 'open') ON CONFLICT DO NOTHING",  # nosec B608
            self._owner(subject),
        )

    def validate_epoch(self, subject: FrozenChatSubject, *, closed_epoch: int) -> None:
        self._owner(subject)
        if type(closed_epoch) is not int or not 1 <= closed_epoch <= 2**63 - 1:
            raise ChatJobsCopyError(EPOCH_CONFLICT)

    def close(self, subject: FrozenChatSubject, *, closed_epoch: int) -> None:
        self.validate_epoch(subject, closed_epoch=closed_epoch)
        self._lock(subject.client_id, exclusive=True)
        row = self._fence(subject)
        if row is None:
            if closed_epoch != 1:
                raise ChatJobsCopyError(EPOCH_CONFLICT)
            self._init_fence(subject)
            row = self._fence(subject)
        if row["epoch"] == closed_epoch:
            return
        if row["state"] != "open" or row["epoch"] != closed_epoch - 1:
            raise ChatJobsCopyError(EPOCH_CONFLICT)
        self._advance(subject, epoch=closed_epoch, state="closed")

    def _advance(self, subject: FrozenChatSubject, *, epoch: int, state: str) -> None:
        marker = self.marker
        updated = self.executor.execute(
            f"UPDATE job_chat_copy_fences SET epoch={marker}, state={marker} "  # nosec B608
            f"WHERE owner_user_id={marker} AND user_pool_id={marker} AND owner_namespace_id={marker}",
            (epoch, state, *self._owner(subject)),
        )
        if updated.rowcount != 1:
            raise ChatJobsCopyError(EPOCH_CONFLICT)

    def _require_closed(self, subject: FrozenChatSubject, closed_epoch: int) -> None:
        self.validate_epoch(subject, closed_epoch=closed_epoch)
        self._lock(subject.client_id)
        row = self._fence(subject)
        if row is None or row["state"] != "closed" or row["epoch"] != closed_epoch:
            raise ChatJobsCopyError(EPOCH_CONFLICT)

    def prepare_admission(
        self,
        command: CreateJobCommand,
        authority: ChatCopyAuthority,
    ) -> dict[str, Any] | None:
        """Validate the original epoch and replay only its exact retained delivery."""
        if (
            not isinstance(authority, ChatCopyAuthority)
            or (command.domain, command.job_type) not in CHAT_COPY_SCOPES
            or command.owner_user_id != authority.subject.client_id
        ):
            raise ChatJobsCopyError(UNQUALIFIED)
        subject = authority.subject
        self._lock(subject.client_id)
        fence = self._fence(subject)
        if fence is None:
            if authority.admission.epoch != 0:
                raise ChatJobsCopyError(FENCED)
            self._init_fence(subject)
            fence = self._fence(subject)
        if fence is None or (fence["state"], fence["epoch"]) != ("open", authority.admission.epoch):
            raise ChatJobsCopyError(FENCED)
        if command.idempotency_key is None:
            return None
        scope = (
            command.domain,
            command.queue,
            command.job_type,
            *self._owner(subject),
            command.idempotency_key,
        )
        if self.postgres:
            self.executor.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('jobs-chat-copy-key:' || %s, 0))",
                (repr(scope),),
            )
        marker = self.marker
        identity = self.executor.execute(
            "SELECT job_uuid, job_id, epoch FROM job_chat_copy_identities "  # nosec B608
            f"WHERE domain={marker} AND queue={marker} AND job_type={marker} "
            f"AND owner_user_id={marker} AND user_pool_id={marker} AND owner_namespace_id={marker} "
            f"AND idempotency_key={marker}",
            scope,
        ).fetchone()
        if identity is None:
            return None
        if identity["epoch"] != authority.admission.epoch:
            raise ChatJobsCopyError(FENCED)
        copies = []
        lock_clause = " FOR KEY SHARE" if self.postgres else ""
        for table in _TABLES[:2]:
            copies.extend(
                self.executor.execute(
                    f"SELECT * FROM {table.table} "  # nosec B608
                    f"WHERE uuid={marker} AND id={marker} AND domain={marker} AND queue={marker} "
                    f"AND job_type={marker} AND owner_user_id={marker} AND idempotency_key={marker} "
                    f"LIMIT 2{lock_clause}",
                    (identity["job_uuid"], identity["job_id"], *scope[:4], command.idempotency_key),
                ).fetchall()
            )
        if len(copies) != 1:
            raise ChatJobsCopyError(UNQUALIFIED)
        row = dict(copies[0])
        if (
            row.get("expired_lease_policy") != command.expired_lease_policy.value
            or row.get("quarantine_threshold") != command.quarantine_threshold
        ):
            raise ChatJobsCopyError(UNQUALIFIED)
        return row

    def register(
        self,
        command: CreateJobCommand,
        authority: ChatCopyAuthority,
        *,
        job_uuid: str,
    ) -> None:
        """Reserve the immutable delivery identity inside actual Jobs admission."""
        values = ", ".join((self.marker,) * 9)
        self.executor.execute(
            "INSERT INTO job_chat_copy_identities("  # nosec B608
            "job_uuid, owner_user_id, user_pool_id, owner_namespace_id, epoch, "
            f"domain, queue, job_type, idempotency_key) VALUES ({values})",
            (
                job_uuid,
                *self._owner(authority.subject),
                authority.admission.epoch,
                command.domain,
                command.queue,
                command.job_type,
                command.idempotency_key,
            ),
        )

    def attach(self, *, job_uuid: str, job_id: int) -> None:
        marker = self.marker
        attached = self.executor.execute(
            f"UPDATE job_chat_copy_identities SET job_id={marker} WHERE job_uuid={marker} AND job_id IS NULL",  # nosec B608
            (job_id, job_uuid),
        )
        if attached.rowcount != 1:
            raise ChatJobsCopyError(UNQUALIFIED)

    def read_registered_delivery(
        self, job: dict[str, Any], authority: ChatCopyAuthority,
    ) -> tuple[dict[str, Any], bool, bool]:
        """Read only the exact registered delivery and its fence under the same Jobs lock."""
        job_id = job.get("id")
        job_uuid, domain, queue, job_type, key = (
            job.get(name) for name in ("uuid", "domain", "queue", "job_type", "idempotency_key")
        )
        subject = authority.subject
        if (
            type(job_id) is not int
            or not 1 <= job_id <= 2**63 - 1
            or not all(isinstance(value, str) and value for value in (job_uuid, domain, queue, job_type, key))
            or (domain, job_type) not in CHAT_COPY_SCOPES
            or job.get("owner_user_id") != subject.client_id
        ):
            raise ChatJobsCopyError(UNQUALIFIED)
        self._lock(subject.client_id)
        marker = self.marker
        scope = (job_uuid, job_id, subject.client_id, domain, queue, job_type, key)
        scope_predicate = (
            f"owner_user_id={marker} AND domain={marker} "
            f"AND queue={marker} AND job_type={marker} AND idempotency_key={marker}"
        )
        identity = self.executor.execute(
            f"SELECT 1 FROM job_chat_copy_identities WHERE job_uuid={marker} AND job_id={marker} "  # nosec B608
            f"AND {scope_predicate} "
            f"AND user_pool_id={marker} AND owner_namespace_id={marker} AND epoch={marker}",
            (*scope, subject.user_pool_id, subject.owner_namespace_id, authority.admission.epoch),
        ).fetchone()
        if identity is None:
            raise ChatJobsCopyError(UNQUALIFIED)
        row_predicate = f"uuid={marker} AND id={marker} AND {scope_predicate}"
        deliveries = self.executor.execute(
            "SELECT payload, NULL AS payload_compressed, FALSE AS archived, status, lease_id, worker_id, leased_until "  # nosec B608
            "FROM jobs "
            f"WHERE {row_predicate} UNION ALL "
            "SELECT payload, payload_compressed, TRUE AS archived, status, NULL, NULL, NULL FROM jobs_archive "
            f"WHERE {row_predicate} LIMIT 2",
            (*scope, *scope),
        ).fetchall()
        if len(deliveries) != 1:
            raise ChatJobsCopyError(UNQUALIFIED)
        row = dict(deliveries[0])
        fence = self._fence(subject)
        is_open = fence is not None and (fence["state"], fence["epoch"]) == ("open", authority.admission.epoch)
        return row, bool(row["archived"]), is_open

    def allows_copy_publication(self, job: dict[str, Any]) -> bool:
        """Check the original authority before returning or adding a content copy."""
        if (job["domain"], job["job_type"]) not in CHAT_COPY_SCOPES:
            return True
        owner = job["owner_user_id"]
        if not owner:
            return False
        if self.postgres:
            isolation = self.executor.execute("SHOW transaction_isolation").fetchone()
            if isolation["transaction_isolation"] != "read committed":
                return False
        self._lock(owner)
        marker = self.marker
        row = self.executor.execute(
            "SELECT f.epoch AS fence_epoch, f.state, j.epoch AS admission_epoch "  # nosec B608
            "FROM job_chat_copy_identities j LEFT JOIN job_chat_copy_fences f "
            "ON f.owner_user_id=j.owner_user_id AND f.user_pool_id=j.user_pool_id "
            "AND f.owner_namespace_id=j.owner_namespace_id "
            f"WHERE j.job_uuid={marker} AND j.job_id={marker} AND j.owner_user_id={marker} "
            f"AND j.domain={marker} AND j.queue={marker} AND j.job_type={marker}",
            (job["uuid"], job["id"], owner, job["domain"], job["queue"], job["job_type"]),
        ).fetchone()
        if row is not None:
            return row["state"] == "open" and row["fence_epoch"] == row["admission_epoch"]
        return (
            self.executor.execute(
                f"SELECT 1 FROM job_chat_copy_fences WHERE owner_user_id={marker} AND epoch > 0 LIMIT 1",  # nosec B608
                (owner,),
            ).fetchone()
            is None
        )

    def require_attachment_admission(self, job_id: int, job_uuid: str | None) -> dict[str, Any] | None:
        """Lock an exact qualifying parent for the attachment and event writes."""
        marker = self.marker
        predicate = f"id={marker} AND uuid IS NOT NULL"
        params: tuple[Any, ...] = (job_id,)
        if job_uuid is not None:
            predicate += f" AND uuid={marker}"
            params += (job_uuid,)
        lock = " FOR KEY SHARE" if self.postgres else ""
        tables = _SIDECAR_PARENTS[:2] if job_uuid is not None else ("jobs",)
        selected = None
        for table in tables:
            for parent in self.executor.execute(
                "SELECT id, uuid, owner_user_id, domain, queue, job_type, request_id, trace_id "  # nosec B608
                f"FROM {table} WHERE {predicate}{lock}",
                params,
            ).fetchall():
                parent_job = dict(parent)
                if not self.allows_copy_publication(parent_job):
                    raise ChatJobsCopyError(FENCED)
                if selected is None:
                    selected = parent_job
        return selected

    def _qualified_where(self, copy: _CopyTable) -> str:
        marker = self.marker
        match = copy.identity_match("c", postgres=self.postgres)
        return f"{match} AND j.user_pool_id={marker} AND j.owner_namespace_id={marker} AND j.epoch < {marker}"

    def _require_qualified_inventory(self, subject: FrozenChatSubject, closed_epoch: int) -> None:
        marker = self.marker
        for copy in _TABLES:
            match = copy.identity_match("c", postgres=self.postgres)
            if (
                self.executor.execute(
                    f"SELECT 1 FROM {copy.table} c "  # nosec B608
                    f"WHERE (c.owner_user_id={marker} OR {_legacy_owner('c')}) AND ({_managed_scope('c')}) "
                    f"AND ({copy.content_predicate('c')}) "
                    f"AND NOT EXISTS (SELECT 1 FROM job_chat_copy_identities j WHERE {match}) LIMIT 1",
                    (subject.client_id,),
                ).fetchone()
                is not None
            ):
                raise ChatJobsCopyError(UNQUALIFIED)
            if (
                self.executor.execute(
                    f"SELECT 1 FROM {copy.table} c JOIN job_chat_copy_identities j ON {match} "  # nosec B608
                    f"WHERE c.owner_user_id={marker} AND j.user_pool_id={marker} "
                    f"AND j.owner_namespace_id={marker} AND j.epoch >= {marker} "
                    f"AND ({_managed_scope('c')}) AND ({copy.content_predicate('c')}) LIMIT 1",
                    (*self._owner(subject), closed_epoch),
                ).fetchone()
                is not None
            ):
                raise ChatJobsCopyError(UNQUALIFIED)

        for table, parent_uuid, id_match, content in _SIDECARS:
            correlation = f"p.uuid={parent_uuid}"
            if table == "job_attachments":
                correlation += " AND p.id=c.job_id"
            parents = " OR ".join(
                f"EXISTS (SELECT 1 FROM {parent} p WHERE {correlation})"  # nosec B608
                for parent in _SIDECAR_PARENTS
            )
            owned_parents = " OR ".join(
                f"EXISTS (SELECT 1 FROM {parent} p WHERE {correlation} "  # nosec B608
                f"AND (p.owner_user_id={marker} OR {_legacy_owner('p')}) AND ({_managed_scope('p')}))"
                for parent in _SIDECAR_PARENTS
            )
            # A recycled numeric Job ID is not enough to identify an orphan.
            if (
                self.executor.execute(
                    f"SELECT 1 FROM {table} c WHERE ({content}) "  # nosec B608
                    f"AND NOT EXISTS (SELECT 1 FROM job_chat_copy_identities j WHERE j.job_uuid={parent_uuid} "
                    f"AND {id_match}) AND (NOT ({parents}) OR {owned_parents}) LIMIT 1",
                    (subject.client_id,) * len(_SIDECAR_PARENTS),
                ).fetchone()
                is not None
            ):
                raise ChatJobsCopyError(UNQUALIFIED)

    def _sidecar_rows(
        self,
        table: str,
        parent_uuid: str,
        id_match: str,
        content: str,
        subject: FrozenChatSubject,
        closed_epoch: int,
        limit: int,
        *,
        lock: bool,
    ) -> list[Any]:
        marker = self.marker
        key = "c.id" if table == "job_attachments" else "c.job_uuid, c.depends_on_job_uuid"
        lock_clause = " FOR UPDATE OF c" if self.postgres and lock else ""
        return self.executor.execute(
            f"SELECT {key} FROM {table} c "  # nosec B608
            f"JOIN job_chat_copy_identities j ON j.job_uuid={parent_uuid} AND {id_match} "
            f"WHERE j.owner_user_id={marker} AND j.user_pool_id={marker} AND j.owner_namespace_id={marker} "
            f"AND ({_managed_scope('j')}) AND j.epoch < {marker} AND ({content}) "
            f"ORDER BY {key} LIMIT {marker}{lock_clause}",
            (*self._owner(subject), closed_epoch, limit),
        ).fetchall()

    def _remaining(
        self,
        copy: _CopyTable,
        subject: FrozenChatSubject,
        closed_epoch: int,
        limit: int,
        *,
        lock: bool,
    ) -> list[Any]:
        marker = self.marker
        lock_clause = " FOR UPDATE OF c" if lock and self.postgres else ""
        return self.executor.execute(
            f"SELECT c.{copy.key} AS locator, c.domain, c.queue, c.job_type "  # nosec B608
            f"FROM {copy.table} c JOIN job_chat_copy_identities j ON {self._qualified_where(copy)} "
            f"WHERE c.owner_user_id={marker} AND ({_managed_scope('c')}) AND ({copy.content_predicate('c')}) "
            f"ORDER BY c.{copy.key} LIMIT {marker}{lock_clause}",
            (subject.user_pool_id, subject.owner_namespace_id, closed_epoch, subject.client_id, limit),
        ).fetchall()

    def redact(
        self,
        subject: FrozenChatSubject,
        *,
        closed_epoch: int,
        limit: int,
    ) -> tuple[int, set[tuple[str, str, str]]]:
        """Redact bounded copies, preserving the accepted key and terminal facts."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ChatJobsCopyError("native_jobs_chat_copy_invalid_limit")
        self._require_closed(subject, closed_epoch)
        self._require_qualified_inventory(subject, closed_epoch)
        affected = 0
        scopes = set()
        marker = self.marker
        for copy in _TABLES:
            if affected == limit:
                break
            rows = self._remaining(copy, subject, closed_epoch, limit - affected, lock=True)
            assignments = [
                f"{field}=NULL" if field != "operation_scope" else "operation_scope='chat-erased'"
                for field in copy.fields
            ]
            if copy.has_status:
                live = "status IN ('queued', 'processing', 'quarantined')"
                now = "NOW()" if self.postgres else "DATETIME('now')"
                assignments.extend(
                    (
                        f"cancelled_at=CASE WHEN {live} THEN {now} ELSE cancelled_at END",
                        f"status=CASE WHEN {live} THEN 'cancelled' ELSE status END",
                        "available_at=NULL",
                        "lease_id=NULL",
                        "worker_id=NULL",
                        "leased_until=NULL",
                    )
                )
            for row in rows:
                updated = self.executor.execute(
                    f"UPDATE {copy.table} SET {', '.join(assignments)} "  # nosec B608
                    f"WHERE {copy.key}={marker} AND owner_user_id={marker} "
                    f"AND domain={marker} AND queue={marker} AND job_type={marker}",
                    (row["locator"], subject.client_id, row["domain"], row["queue"], row["job_type"]),
                ).rowcount
                if updated != 1:
                    raise ChatJobsCopyError(UNQUALIFIED)
                affected += updated
                if copy.table == "jobs":
                    scopes.add((row["domain"], row["queue"], row["job_type"]))
        for sidecar in _SIDECARS:
            if affected == limit:
                break
            rows = self._sidecar_rows(*sidecar, subject, closed_epoch, limit - affected, lock=True)
            for row in rows:
                if sidecar[0] == "job_attachments":
                    changed = self.executor.execute(
                        f"DELETE FROM job_attachments WHERE id={marker}",  # nosec B608
                        (row["id"],),
                    )
                else:
                    changed = self.executor.execute(
                        "UPDATE job_dependencies SET depends_on_cancellation_reason=NULL "  # nosec B608
                        f"WHERE job_uuid={marker} AND depends_on_job_uuid={marker}",
                        (row["job_uuid"], row["depends_on_job_uuid"]),
                    )
                if changed.rowcount != 1:
                    raise ChatJobsCopyError(UNQUALIFIED)
                affected += 1
        return affected, scopes

    def verify(self, subject: FrozenChatSubject, *, closed_epoch: int) -> None:
        """Prove closed authority and absence of every qualified or unknown copy."""
        self._require_closed(subject, closed_epoch)
        self._require_qualified_inventory(subject, closed_epoch)
        if any(self._remaining(copy, subject, closed_epoch, 1, lock=False) for copy in _TABLES):
            raise ChatJobsCopyError(REMAINING)
        if any(self._sidecar_rows(*sidecar, subject, closed_epoch, 1, lock=False) for sidecar in _SIDECARS):
            raise ChatJobsCopyError(REMAINING)

    def reopen(self, subject: FrozenChatSubject, *, closed_epoch: int) -> None:
        self.validate_epoch(subject, closed_epoch=closed_epoch)
        self._lock(subject.client_id, exclusive=True)
        row = self._fence(subject)
        if row is None or row["epoch"] != closed_epoch:
            raise ChatJobsCopyError(EPOCH_CONFLICT)
        if row["state"] == "open":
            return
        self.verify(subject, closed_epoch=closed_epoch)
        self._advance(subject, epoch=closed_epoch, state="open")
