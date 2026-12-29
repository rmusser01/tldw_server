"""Install workspace artifact snapshot identity columns and receipt storage on existing databases."""

from __future__ import annotations

import sqlite3
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import (
    WORKSPACE_ARTIFACT_RECEIPTS_PREDICATE,
    build_workspace_artifact_receipts_policy,
)
from tldw_Server_API.app.core.DB_Management.chacha import schema_sql
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

_TABLE = "workspace_artifact_export_receipts"
_POLICY_NAME = "workspace_artifact_export_receipts_tenant_isolation"


def sqlite_workspace_artifact_receipts_ready(conn: sqlite3.Connection) -> bool:
    """Return True when SQLite already has the receipt table and version metadata columns."""
    table_row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (_TABLE,),
    ).fetchone()
    if table_row is None:
        return False
    version_cols = {row[1] for row in conn.execute("PRAGMA table_info('workspace_artifact_versions')")}
    return {"content_type", "schema_version"} <= version_cols


def postgres_workspace_artifact_receipts_ready(ctx: Any, conn: Any, *, repair: bool) -> bool:
    """Verify without writes on ordinary opens. Install under the existing ChaCha migration lock."""
    rows = ctx.backend.execute(
        """
        SELECT pg_has_role(current_user, art.relowner, 'USAGE') AS owns_workspace_artifacts,
               ver.oid IS NOT NULL AS versions_present,
               EXISTS(
                   SELECT 1 FROM pg_attribute a
                   WHERE a.attrelid = ver.oid AND a.attname = 'content_type' AND NOT a.attisdropped
               ) AS has_content_type,
               EXISTS(
                   SELECT 1 FROM pg_attribute a
                   WHERE a.attrelid = ver.oid AND a.attname = 'schema_version' AND NOT a.attisdropped
               ) AS has_schema_version,
               receipt.oid IS NOT NULL AS receipt_present,
               receipt.relrowsecurity,
               receipt.relforcerowsecurity,
               p.policyname,
               p.permissive,
               p.roles::text,
               p.cmd,
               p.qual,
               p.with_check
          FROM pg_class art
          LEFT JOIN pg_class ver ON ver.relnamespace = art.relnamespace AND ver.relname = 'workspace_artifact_versions'
          LEFT JOIN pg_class receipt ON receipt.relnamespace = art.relnamespace AND receipt.relname = %s
          LEFT JOIN pg_policies p ON p.schemaname = current_schema() AND p.tablename = receipt.relname
         WHERE art.oid = to_regclass('workspace_artifacts')
        """,
        (_TABLE,),
        connection=conn,
    ).rows
    if not rows:
        return False
    state = rows[0]
    normalize = ctx.normalize_postgres_catalog_expression
    expected = normalize(WORKSPACE_ARTIFACT_RECEIPTS_PREDICATE)
    policy_ready = (
        bool(state["receipt_present"])
        and len(rows) == 1
        and bool(state["relrowsecurity"])
        and bool(state["relforcerowsecurity"])
        and state["policyname"] == _POLICY_NAME
        and state["permissive"] == "PERMISSIVE"
        and state["roles"] == "{public}"
        and state["cmd"] == "ALL"
        and all(normalize(state[field]) == expected for field in ("qual", "with_check"))
    )
    if state["versions_present"] and state["has_content_type"] and state["has_schema_version"] and policy_ready:
        return True
    if not state["owns_workspace_artifacts"]:
        raise SchemaError(
            "Run ChaCha schema initialization as the workspace_artifacts owner to install artifact export receipts."
        )
    if not repair:
        return False
    ctx.backend.execute(
        "ALTER TABLE workspace_artifact_versions ADD COLUMN IF NOT EXISTS content_type TEXT",
        connection=conn,
    )
    ctx.backend.execute(
        "ALTER TABLE workspace_artifact_versions ADD COLUMN IF NOT EXISTS schema_version INTEGER",
        connection=conn,
    )
    for statement in schema_sql.workspace_artifact_receipt_schema(postgres=True):
        ctx.backend.execute(statement, connection=conn)
    for statement in build_workspace_artifact_receipts_policy():
        ctx.backend.execute(statement, connection=conn)
    # Propagate existing non-owner DML privileges from workspace_artifacts so upgraded
    # deployments keep runtime roles working on the new receipt table and sequence.
    ctx.backend.execute(
        """
        DO $artifact_receipt_grants$
        DECLARE existing RECORD;
        DECLARE seq_name TEXT;
        BEGIN
          seq_name := pg_get_serial_sequence('workspace_artifact_export_receipts', 'receipt_id');
          FOR existing IN
            SELECT acl.privilege_type, acl.grantee,
                   CASE WHEN acl.grantee = 0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(acl.grantee)) END AS role_name
            FROM pg_class c CROSS JOIN LATERAL aclexplode(c.relacl) acl
            WHERE c.oid = to_regclass('workspace_artifacts') AND acl.grantee <> c.relowner
              AND acl.privilege_type IN ('SELECT', 'INSERT', 'DELETE')
          LOOP
            EXECUTE format('GRANT %s ON workspace_artifact_export_receipts TO %s', existing.privilege_type, existing.role_name);
            IF existing.privilege_type = 'INSERT' AND seq_name IS NOT NULL THEN
              EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE %s TO %s', seq_name, existing.role_name);
            END IF;
          END LOOP;
        END
        $artifact_receipt_grants$
        """,
        connection=conn,
    )
    return True
