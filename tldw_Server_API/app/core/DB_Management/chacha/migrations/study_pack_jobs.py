"""Install the private job receipt alongside existing Study Pack content."""

import sqlite3
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_study_owner_policy
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

_TABLE = "study_pack_job_receipts"
_DDL = """CREATE TABLE IF NOT EXISTS study_pack_job_receipts (
    client_id TEXT NOT NULL,
    job_key TEXT NOT NULL,
    result_json TEXT,
    PRIMARY KEY (client_id, job_key)
)"""


def ensure_sqlite_study_pack_job_receipts(conn: sqlite3.Connection) -> None:
    """An existing table is the durable catalog marker for this additive upgrade."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (_TABLE,)).fetchone()
    if row is None:
        conn.execute(_DDL)
    elif " ".join(str(row[0]).split()) != " ".join(_DDL.replace(" IF NOT EXISTS", "").split()):
        raise SchemaError("Unexpected study_pack_job_receipts schema.")


def _sync_study_pack_job_receipt_grants(ctx: Any, conn: Any) -> None:
    """Copy Study Pack DML privileges (including DELETE for DSR erasure) onto receipts."""
    ctx.backend.execute(
        """
        DO $study_grants$
        DECLARE existing RECORD;
        BEGIN
          FOR existing IN
            SELECT acl.privilege_type, acl.grantee,
                   CASE WHEN acl.grantee = 0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(acl.grantee)) END AS role_name
            FROM pg_class c CROSS JOIN LATERAL aclexplode(c.relacl) acl
            WHERE c.oid = to_regclass('study_packs') AND acl.grantee <> c.relowner
              AND acl.privilege_type IN ('SELECT', 'INSERT', 'UPDATE', 'DELETE')
          LOOP
            EXECUTE format('GRANT %s ON study_pack_job_receipts TO %s', existing.privilege_type, existing.role_name);
          END LOOP;
        END
        $study_grants$
        """,
        connection=conn,
    )


def postgres_study_pack_job_receipts_ready(ctx: Any, conn: Any, *, repair: bool) -> bool:
    """Verify without writes on ordinary opens. Install under the existing ChaCha migration lock."""
    rows = ctx.backend.execute(
        """
        SELECT pg_has_role(current_user, pack.relowner, 'USAGE') AS owns_study_packs,
               receipt.oid IS NOT NULL AS present, receipt.relrowsecurity, receipt.relforcerowsecurity,
               EXISTS(
                 SELECT 1
                   FROM LATERAL aclexplode(pack.relacl) pack_acl
                  WHERE pack_acl.grantee <> pack.relowner
                    AND pack_acl.privilege_type = 'DELETE'
                    AND NOT EXISTS (
                      SELECT 1
                        FROM LATERAL aclexplode(receipt.relacl) receipt_acl
                       WHERE receipt_acl.grantee = pack_acl.grantee
                         AND receipt_acl.privilege_type = 'DELETE'
                    )
               ) AS missing_delete_grant,
               ARRAY(SELECT a.attname || ' ' || format_type(a.atttypid, a.atttypmod)
                            || CASE WHEN a.attnotnull THEN ' NOT NULL' ELSE '' END
                     FROM pg_attribute a WHERE a.attrelid = receipt.oid AND a.attnum > 0 AND NOT a.attisdropped
                     ORDER BY a.attnum) AS columns,
               EXISTS(SELECT 1 FROM pg_index i
                      WHERE i.indrelid = receipt.oid AND i.indisprimary AND i.indisvalid AND i.indimmediate
                        AND i.indnkeyatts = 2 AND pg_get_indexdef(i.indexrelid, 1, true) = 'client_id'
                        AND pg_get_indexdef(i.indexrelid, 2, true) = 'job_key') AS owner_job_key,
               p.policyname, p.permissive, p.roles::text, p.cmd, p.qual, p.with_check
          FROM pg_class pack
          LEFT JOIN pg_class receipt ON receipt.relnamespace = pack.relnamespace AND receipt.relname = %s
          LEFT JOIN pg_policies p ON p.schemaname = current_schema() AND p.tablename = receipt.relname
         WHERE pack.oid = to_regclass('study_packs')
        """,
        (_TABLE,), connection=conn,
    ).rows
    if not rows:
        raise SchemaError("Missing study_packs table during receipt initialization.")
    state = rows[0]
    if state["present"]:
        if not state["owner_job_key"] or list(state["columns"]) != [
            "client_id text NOT NULL", "job_key text NOT NULL", "result_json text",
        ]:
            raise SchemaError("Unexpected study_pack_job_receipts schema.")
        normalize = ctx.normalize_postgres_catalog_expression
        expected_nullif = normalize("client_id = NULLIF(current_setting('app.current_user_id', true), '')")
        expected_legacy = normalize("client_id = current_setting('app.current_user_id', true)")
        if (
            len(rows) != 1 or not state["relrowsecurity"] or not state["relforcerowsecurity"]
            or state["policyname"] != "study_pack_job_receipts_tenant_isolation"
            or state["permissive"] != "PERMISSIVE" or state["roles"] != "{public}" or state["cmd"] != "ALL"
        ):
            raise SchemaError("Unexpected study_pack_job_receipts owner policy.")
        actual = [normalize(state[field]) for field in ("qual", "with_check")]
        if all(expr == expected_nullif for expr in actual):
            pass
        elif all(expr == expected_legacy for expr in actual):
            if not state["owns_study_packs"]:
                raise SchemaError(
                    "Run ChaCha schema initialization as the study_packs owner to tighten "
                    "the study_pack_job_receipts RLS policy."
                )
            if not repair:
                return False
            ctx.backend.execute(build_study_owner_policy(_TABLE), connection=conn)
        else:
            raise SchemaError("Unexpected study_pack_job_receipts owner policy.")
        if state.get("missing_delete_grant"):
            if not state["owns_study_packs"]:
                raise SchemaError(
                    "Run ChaCha schema initialization as the study_packs owner to grant DELETE on study_pack_job_receipts."
                )
            if not repair:
                return False
            _sync_study_pack_job_receipt_grants(ctx, conn)
        return True
    if not state["owns_study_packs"]:
        raise SchemaError("Run ChaCha schema initialization as the study_packs owner to install job receipts.")
    if repair:
        ctx.backend.execute(_DDL, connection=conn)
        ctx.backend.execute(build_study_owner_policy(_TABLE), connection=conn)
        _sync_study_pack_job_receipt_grants(ctx, conn)
    return repair
