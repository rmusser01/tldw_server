"""Package-owned PostgreSQL row-level security helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import SchemaError

try:
    from loguru import logger
except ImportError:  # pragma: no cover - defensive fallback
    import logging

    logger = logging.getLogger("media_db_postgres_rls")


# These tables follow the effective parent visibility (including team and org
# sharing). A derivative's client_id can identify its writer, not its audience.
MEDIA_CHILDREN = (
    "transcripts", "mediachunks", "unvectorizedmediachunks", "mediafiles",
    "visualdocuments", "documentversions", "documentstructureindex", "claims",
)
PRIVATE_DOCUMENTS = ("document_annotations", "document_reading_progress", "document_parsed_references_cache")
PERSONAL_TABLES = ("audio_presets",)

POSTGRES_OWNER_PUBLICATION_TABLES = (
    "claims_cluster_publication_heads",
    "claims_cluster_publication_receipts",
    "ingestion_sink_receipts",
)


POSTGRES_OWNER_SCOPED_TABLES = (
    *POSTGRES_OWNER_PUBLICATION_TABLES,
    "claims_verification_counts",
)


def _postgres_policy_exists(db: Any, conn: Any, table: str, policy: str) -> bool:
    """Check whether a named RLS policy exists for the given table."""

    try:
        result = db.backend.execute(
            "SELECT 1 FROM pg_policies WHERE schemaname = current_schema() AND tablename = %s AND policyname = %s",
            (table, policy),
            connection=conn,
        )
        rows = getattr(result, "rows", None)
        return bool(rows)
    except BackendDatabaseError as exc:
        logger.warning(
            f"Failed to inspect Postgres RLS policy '{policy}' on table '{table}': {exc}"
        )
        return False


@dataclass(frozen=True)
class PostgresPolicy:
    """One public, permissive RLS policy expected in the Media catalog."""

    name: str
    using: str
    command: Literal["ALL", "UPDATE"] = "ALL"
    with_check: str | None = None

    @property
    def check(self) -> str:
        return self.using if self.with_check is None else self.with_check


def postgres_policy_sets(backend: Any) -> dict[str, list[PostgresPolicy]]:
    """Return the canonical shared-content predicates for setup and validation."""

    ident = backend.escape_identifier

    # Uncorrelated scalar reads become statement InitPlans. Scope installation
    # still replaces these values on every pool checkout; no session identity
    # or membership result is cached between statements.
    org_array = "COALESCE(string_to_array(NULLIF((SELECT current_setting('app.org_ids', true)), ''), ',')::BIGINT[], ARRAY[]::BIGINT[])"
    team_array = "COALESCE(string_to_array(NULLIF((SELECT current_setting('app.team_ids', true)), ''), ',')::BIGINT[], ARRAY[]::BIGINT[])"
    current_user = "(SELECT current_setting('app.current_user_id', true))"
    is_admin = "COALESCE((SELECT current_setting('app.is_admin', true)), '0') = '1'"
    not_deleted_predicate = f"COALESCE({ident('media')}.deleted, FALSE) = FALSE"

    personal_predicate = (
        f"(COALESCE({ident('media')}.visibility, 'personal') = 'personal' "
        f"AND (COALESCE({ident('media')}.owner_user_id::TEXT, {ident('media')}.client_id) = {current_user}))"
    )
    team_predicate = (
        f"({ident('media')}.visibility = 'team' "
        f"AND {ident('media')}.team_id IS NOT NULL "
        f"AND {ident('media')}.team_id = ANY({team_array}))"
    )
    org_predicate = (
        f"({ident('media')}.visibility = 'org' "
        f"AND {ident('media')}.org_id IS NOT NULL "
        f"AND {ident('media')}.org_id = ANY({org_array}))"
    )
    marked_clone_predicate = (
        f"({ident('media')}.system_operation_kind = 'shared_workspace_clone' "
        f"AND {ident('media')}.system_operation_id IS NOT NULL "
        f"AND length({ident('media')}.system_operation_id) BETWEEN 1 AND 255 "
        f"AND {ident('media')}.system_source_identity IS NOT NULL "
        f"AND length({ident('media')}.system_source_identity) BETWEEN 1 AND 255 "
        f"AND {ident('media')}.system_content_hash ~ '^[0-9a-f]{{64}}$')"
    )
    ordinary_scope = f"({personal_predicate} OR {team_predicate} OR {org_predicate})"
    media_access_predicate = (
        f"({is_admin} OR "
        f"({not_deleted_predicate} AND {ordinary_scope}) OR "
        f"({personal_predicate} AND {marked_clone_predicate}))"
    )
    pending_keyword_predicate = (
        "(EXISTS ("
        f"SELECT 1 FROM {ident('media')} AS owned_media "  # nosec B608
        f"WHERE owned_media.id = {ident('operationownedclonekeywords')}.media_id "
        f"AND COALESCE(owned_media.owner_user_id::TEXT, owned_media.client_id) = {current_user} "
        "AND owned_media.system_operation_kind = 'shared_workspace_clone' "
        "AND owned_media.system_operation_id IS NOT NULL "
        "AND owned_media.system_source_identity IS NOT NULL "
        "AND owned_media.system_content_hash IS NOT NULL))"
    )

    child_policies = {}
    for table in (*MEDIA_CHILDREN, *PRIVATE_DOCUMENTS):
        visible = (
            f"EXISTS (SELECT 1 FROM media AS parent WHERE parent.id = {ident(table)}.media_id)"  # nosec B608
        )
        if table in PRIVATE_DOCUMENTS:
            visible = f"user_id = NULLIF(current_setting('app.current_user_id', true), '') AND {visible}"
        child_policies[table] = [PostgresPolicy("content_access", visible)]
    for table in PERSONAL_TABLES:
        child_policies[table] = [
            PostgresPolicy("content_access", "user_id = NULLIF(current_setting('app.current_user_id', true), '')")
        ]

    return {
        **child_policies,
        "media": [
            PostgresPolicy("media_visibility_access", media_access_predicate),
            # Old rows still qualify only through media_visibility_access.
            PostgresPolicy(
                "media_tombstone_update",
                "FALSE",
                command="UPDATE",
                with_check=(
                    f"({ident('media')}.deleted IS TRUE "
                    f"AND {ident('media')}.system_operation_id IS NULL AND {ordinary_scope})"
                ),
            ),
        ],
        "sync_log": [
            PostgresPolicy("sync_scope_admin", is_admin),
            PostgresPolicy("sync_scope_personal", f"{ident('sync_log')}.client_id = {current_user}"),
            PostgresPolicy(
                "sync_scope_org",
                f"{ident('sync_log')}.org_id IS NOT NULL AND {ident('sync_log')}.org_id = ANY({org_array})",
            ),
            PostgresPolicy(
                "sync_scope_team",
                f"{ident('sync_log')}.team_id IS NOT NULL AND {ident('sync_log')}.team_id = ANY({team_array})",
            ),
        ],
        "claim_vector_work": [
            PostgresPolicy(
                "claim_vector_media_access",
                f"({is_admin} OR EXISTS (SELECT 1 FROM media vm WHERE vm.id = claim_vector_work.media_id "  # nosec B608 - static scope predicate
                "AND (claim_vector_work.owner_user_id = '' OR COALESCE(vm.owner_user_id::TEXT, vm.client_id) "
                "= claim_vector_work.owner_user_id)))",
            ),
        ],
        "operationownedclonekeywords": [
            PostgresPolicy("owned_clone_pending_keyword_access", pending_keyword_predicate),
        ],
        **{
            table: [PostgresPolicy(f"{table}_owner", "owner_user_id = NULLIF(current_setting('app.current_user_id', true), '')")]
            for table in POSTGRES_OWNER_SCOPED_TABLES
        },
    }


def _ensure_content_policy(backend: Any, conn: Any, table: str, definition: PostgresPolicy) -> None:
    """Install policies for the fixed table lists while older schemas are upgrading."""
    present = backend.execute(
        "SELECT to_regclass(%s) IS NOT NULL AS present",
        (table,),
        connection=conn,
    )
    # Some migration steps refresh policies before all tables exist.
    if not present.rows or not present.rows[0].get("present"):
        return
    policy_name, predicate = definition.name, definition.using
    policy = backend.escape_identifier(policy_name)
    backend.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY", connection=conn)
    backend.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY", connection=conn)
    unexpected = backend.execute(
        "SELECT 1 FROM pg_policies WHERE schemaname = current_schema() "
        "AND tablename = %s AND policyname <> %s",
        (table, policy_name),
        connection=conn,
    )
    if unexpected.rows:
        raise SchemaError(f"PostgreSQL content RLS policy catalog drifted for {table}")
    backend.execute(f"DROP POLICY IF EXISTS {policy} ON {table}", connection=conn)
    if policy_name == "content_access":
        ddl = f"CREATE POLICY content_access ON {table} FOR ALL USING ({predicate}) WITH CHECK ({predicate})"
    else:
        # Existing publication receipts retain their original per-table policy names.
        ddl = f"CREATE POLICY {policy} ON {table} FOR ALL USING ({predicate}) WITH CHECK ({predicate})"
    backend.execute(ddl, connection=conn)


def _ensure_postgres_rls(db: Any, conn: Any) -> None:
    """Ensure row-level security policies exist for shared content tables."""
    backend = db.backend
    ident = backend.escape_identifier
    policy_sets = postgres_policy_sets(backend)

    # These tables hold owner-scoped domain metadata and counters, not shared
    # lifecycle records. No admin/team widening: only the actual Media scope
    # owner may read or write them, while claim_vector_work stays scoped to its
    # media owner policy.
    for table in (*POSTGRES_OWNER_SCOPED_TABLES, "claim_vector_work"):
        _ensure_content_policy(backend, conn, table, policy_sets[table][0])
    for table in MEDIA_CHILDREN:
        _ensure_content_policy(backend, conn, table, policy_sets[table][0])
    for table in PRIVATE_DOCUMENTS:
        _ensure_content_policy(backend, conn, table, policy_sets[table][0])
    for table in PERSONAL_TABLES:
        _ensure_content_policy(backend, conn, table, policy_sets[table][0])

    old_media_policies = [
        "media_scope_admin",
        "media_scope_personal",
        "media_scope_org",
        "media_scope_team",
    ]
    for old_policy in old_media_policies:
        try:
            if db._postgres_policy_exists(conn, "media", old_policy):
                backend.execute(
                    f"DROP POLICY IF EXISTS {backend.escape_identifier(old_policy)} ON {ident('media')}",
                    connection=conn,
                )
                logger.debug(f"Dropped old media policy: {old_policy}")
        except BackendDatabaseError as exc:
            logger.warning(f"Could not drop old media policy '{old_policy}': {exc}")

    try:
        backend.execute(
            f"ALTER TABLE {ident('media')} ENABLE ROW LEVEL SECURITY",
            connection=conn,
        )
        backend.execute(
            f"ALTER TABLE {ident('media')} FORCE ROW LEVEL SECURITY",
            connection=conn,
        )
    except BackendDatabaseError as exc:
        logger.warning(f"Could not enable RLS for media table: {exc}")

    for definition in policy_sets["media"]:
        policy_name = definition.name
        try:
            try:
                backend.execute(
                    f"DROP POLICY IF EXISTS {backend.escape_identifier(policy_name)} ON {ident('media')}",
                    connection=conn,
                )
            except BackendDatabaseError as exc:
                logger.warning(
                    f"Could not drop existing media policy '{policy_name}': {exc}"
                )
            backend.execute(
                f"""
                CREATE POLICY {backend.escape_identifier(policy_name)} ON {ident('media')}
                FOR {definition.command}
                USING ({definition.using})
                WITH CHECK ({definition.check})
                """,
                connection=conn,
            )
        except BackendDatabaseError as exc:
            logger.warning(f"Skipping creation of media policy '{policy_name}': {exc}")

    pending_table = ident("operationownedclonekeywords")
    try:
        backend.execute(
            f"ALTER TABLE {pending_table} ENABLE ROW LEVEL SECURITY",
            connection=conn,
        )
        backend.execute(
            f"ALTER TABLE {pending_table} FORCE ROW LEVEL SECURITY",
            connection=conn,
        )
    except BackendDatabaseError as exc:
        logger.warning(f"Could not enable RLS for pending clone keywords: {exc}")

    for definition in policy_sets["operationownedclonekeywords"]:
        policy_name, predicate = definition.name, definition.using
        try:
            backend.execute(
                f"DROP POLICY IF EXISTS {backend.escape_identifier(policy_name)} "
                f"ON {pending_table}",
                connection=conn,
            )
            backend.execute(
                f"""
                CREATE POLICY {backend.escape_identifier(policy_name)} ON {pending_table}
                FOR ALL
                USING ({predicate})
                WITH CHECK ({predicate})
                """,
                connection=conn,
            )
        except BackendDatabaseError as exc:
            logger.warning(
                f"Skipping creation of pending clone keyword policy '{policy_name}': {exc}"
            )

    try:
        backend.execute(
            f"ALTER TABLE {ident('sync_log')} ENABLE ROW LEVEL SECURITY",
            connection=conn,
        )
        backend.execute(
            f"ALTER TABLE {ident('sync_log')} FORCE ROW LEVEL SECURITY",
            connection=conn,
        )
    except BackendDatabaseError as exc:
        logger.warning(f"Could not enable RLS for sync_log table: {exc}")

    for definition in policy_sets["sync_log"]:
        policy_name, predicate = definition.name, definition.using
        try:
            if db._postgres_policy_exists(conn, "sync_log", policy_name):
                backend.execute(
                    f"""
                    ALTER POLICY {backend.escape_identifier(policy_name)} ON {ident("sync_log")}
                    USING ({predicate})
                    WITH CHECK ({predicate})
                    """,
                    connection=conn,
                )
            else:
                backend.execute(
                    f"""
                    CREATE POLICY {backend.escape_identifier(policy_name)} ON {ident('sync_log')}
                    FOR ALL
                    USING ({predicate})
                    WITH CHECK ({predicate})
                    """,
                    connection=conn,
                )
        except BackendDatabaseError as exc:
            logger.warning(f"Skipping setup of sync_log policy '{policy_name}': {exc}")


__all__ = [
    "_ensure_postgres_rls",
    "_postgres_policy_exists",
]
