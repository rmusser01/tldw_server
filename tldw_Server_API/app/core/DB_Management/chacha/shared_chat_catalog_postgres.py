"""Verify shared-chat PostgreSQL authority without repairing deployed catalogs."""

from __future__ import annotations

from typing import Any

_THREADS = "shared_workspace_chat_threads"
_REQUESTS = "shared_workspace_chat_requests"
_GUARD = "shared_chat_request_admission_identity"
_INVALID = "shared_workspace_chat_catalog_invalid"

_COLUMNS = {
    _THREADS: (
        ("recipient_user_id", "text", True, None),
        ("share_id", "bigint", True, None),
        ("conversation_id", "text", True, None),
        ("owner_user_id", "text", True, None),
        ("workspace_id", "text", True, None),
        ("created_at", "timestamp with time zone", True, "CURRENT_TIMESTAMP"),
        ("updated_at", "timestamp with time zone", True, "CURRENT_TIMESTAMP"),
    ),
    _REQUESTS: (
        ("recipient_user_id", "text", True, None),
        ("share_id", "bigint", True, None),
        ("request_id", "text", True, None),
        ("request_fingerprint", "text", True, None),
        ("conversation_id", "text", True, None),
        ("status", "text", True, None),
        ("lease_epoch", "integer", True, "1"),
        ("lease_token", "text", False, None),
        ("lease_expires_at", "timestamp with time zone", False, None),
        ("source_mode", "text", False, None),
        ("source_ids_json", "text", False, None),
        ("source_snapshot_hash", "text", False, None),
        ("provider", "text", False, None),
        ("model", "text", False, None),
        ("user_message_id", "text", False, None),
        ("assistant_message_id", "text", False, None),
        ("error_code", "text", False, None),
        ("created_at", "timestamp with time zone", True, "CURRENT_TIMESTAMP"),
        ("updated_at", "timestamp with time zone", True, "CURRENT_TIMESTAMP"),
        ("completed_at", "timestamp with time zone", False, None),
    ),
}
_CONSTRAINTS = {
    _THREADS: (
        "CHECK ((char_length(btrim(owner_user_id)) > 0))",
        "CHECK ((char_length(btrim(recipient_user_id)) > 0))",
        "CHECK ((share_id > 0))",
        "FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE",
        "PRIMARY KEY (recipient_user_id, share_id)",
        "UNIQUE (conversation_id)",
        "UNIQUE (recipient_user_id, share_id, conversation_id)",
    ),
    _REQUESTS: (
        "CHECK ((char_length(btrim(recipient_user_id)) > 0))",
        "CHECK ((lease_epoch >= 1))",
        "CHECK ((share_id > 0))",
        "CHECK ((source_mode = ANY (ARRAY['all'::text, 'include'::text])))",
        "CHECK ((status = ANY (ARRAY['in_progress'::text, 'retryable'::text, 'completed'::text, 'conflicted'::text])))",
        "FOREIGN KEY (assistant_message_id) REFERENCES messages(id) ON DELETE SET NULL",
        "FOREIGN KEY (recipient_user_id, share_id, conversation_id) REFERENCES "
        "shared_workspace_chat_threads(recipient_user_id, share_id, conversation_id) ON DELETE CASCADE",
        "FOREIGN KEY (user_message_id) REFERENCES messages(id) ON DELETE SET NULL",
        "PRIMARY KEY (recipient_user_id, share_id, request_id)",
    ),
}
_INDEXES = {
    _THREADS: (
        ("idx_shared_workspace_chat_threads_conversation", False, "conversation_id"),
        ("shared_workspace_chat_threads_conversation_id_key", True, "conversation_id"),
        ("shared_workspace_chat_threads_pkey", True, "recipient_user_id, share_id"),
        ("shared_workspace_chat_threads_recipient_user_id_share_id_co_key", True, "recipient_user_id, share_id, conversation_id"),
    ),
    _REQUESTS: (
        ("idx_shared_workspace_chat_requests_share_updated", False, "share_id, updated_at"),
        ("idx_shared_workspace_chat_requests_status_lease", False, "status, lease_expires_at"),
        ("idx_shared_workspace_chat_requests_status_updated", False, "status, updated_at"),
        ("shared_workspace_chat_requests_pkey", True, "recipient_user_id, share_id, request_id"),
    ),
}

# Canonical PostgreSQL deparsing of the installed v61 policy trees. Keep grouping
# intact so a policy with the same terms and different Boolean logic fails.
_POLICIES = {
    _THREADS: """
      ((recipient_user_id = current_setting('app.current_user_id'::text, true))
       AND (EXISTS ( SELECT 1 FROM conversations conversation
         WHERE ((conversation.id = shared_workspace_chat_threads.conversation_id)
           AND (conversation.client_id = current_setting('app.current_user_id'::text, true))
           AND (conversation.client_id = shared_workspace_chat_threads.recipient_user_id)
           AND (conversation.deleted = false)))))
    """,
    _REQUESTS: """
      ((recipient_user_id = current_setting('app.current_user_id'::text, true))
       AND (EXISTS ( SELECT 1 FROM shared_workspace_chat_threads thread
         WHERE ((thread.recipient_user_id = shared_workspace_chat_requests.recipient_user_id)
           AND (thread.share_id = shared_workspace_chat_requests.share_id)
           AND (thread.conversation_id = shared_workspace_chat_requests.conversation_id))))
       AND (EXISTS ( SELECT 1 FROM conversations conversation
         WHERE ((conversation.id = shared_workspace_chat_requests.conversation_id)
           AND (conversation.client_id = current_setting('app.current_user_id'::text, true))
           AND (conversation.client_id = shared_workspace_chat_requests.recipient_user_id)
           AND (conversation.deleted = false))))
       AND ((user_message_id IS NULL) OR (EXISTS ( SELECT 1 FROM messages user_message
         WHERE ((user_message.id = shared_workspace_chat_requests.user_message_id)
           AND (user_message.conversation_id = shared_workspace_chat_requests.conversation_id)
           AND (user_message.client_id = current_setting('app.current_user_id'::text, true))
           AND (user_message.client_id = shared_workspace_chat_requests.recipient_user_id)))))
       AND ((assistant_message_id IS NULL) OR (EXISTS ( SELECT 1 FROM messages assistant_message
         WHERE ((assistant_message.id = shared_workspace_chat_requests.assistant_message_id)
           AND (assistant_message.conversation_id = shared_workspace_chat_requests.conversation_id)
           AND (assistant_message.client_id = current_setting('app.current_user_id'::text, true))
           AND (assistant_message.client_id = shared_workspace_chat_requests.recipient_user_id))))))
    """,
}

_GUARD_BODY = """
BEGIN
  IF NEW.recipient_user_id IS DISTINCT FROM OLD.recipient_user_id
    OR NEW.share_id IS DISTINCT FROM OLD.share_id
    OR NEW.request_id IS DISTINCT FROM OLD.request_id
    OR NEW.request_fingerprint IS DISTINCT FROM OLD.request_fingerprint
    OR NEW.conversation_id IS DISTINCT FROM OLD.conversation_id
    OR NEW.chat_admission_json IS DISTINCT FROM OLD.chat_admission_json
  THEN
    RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = 'shared_chat_request_admission_immutable';
  END IF;
  RETURN NEW;
END;
"""

_RELATIONS_SQL = """
    SELECT c.oid, c.relname AS name, c.relkind, c.relpersistence,
           c.relrowsecurity, c.relforcerowsecurity, c.oid = to_regclass(quote_ident(c.relname)) AS visible,
           n.nspname = current_schema() AS in_schema, c.reloftype <> 0 AS typed_relation,
           quote_ident(n.nspname) || '.' || quote_ident(c.relname) AS qualified_name,
           EXISTS (SELECT 1 FROM pg_inherits i WHERE c.oid IN (i.inhrelid, i.inhparent)) AS inherited
      FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE (n.nspname = current_schema() OR n.oid = pg_my_temp_schema() OR c.oid = to_regclass(quote_ident(c.relname)))
       AND (lower(c.relname) IN ('shared_workspace_chat_threads', 'shared_workspace_chat_requests')
            OR starts_with(lower(c.relname), 'idx_shared_workspace_chat_'))
"""


def _require_table_shape(backend: Any, conn: Any, table: dict[str, Any], *, require_admission: bool) -> None:
    oid, name = table["oid"], table["name"]
    columns = backend.execute(
        """
        SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS data_type, a.attnotnull,
               pg_get_expr(d.adbin, d.adrelid) AS default_expression,
               a.attidentity = '' AND a.attgenerated = '' AND NOT a.attisdropped AS ordinary
          FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
         WHERE a.attrelid = %s AND a.attnum > 0 ORDER BY a.attnum
        """,
        (oid,), connection=conn,
    ).rows
    expected = _COLUMNS[name]
    if name == _REQUESTS and require_admission:
        expected += (("chat_admission_json", "text", False, None),)
    if any(not row["ordinary"] for row in columns) or tuple(
        (row["attname"], row["data_type"], row["attnotnull"], row["default_expression"])
        for row in columns
    ) != expected:
        raise ValueError(_INVALID)

    constraints = backend.execute(
        """
        SELECT k.contype, pg_get_constraintdef(k.oid) AS definition,
               k.convalidated AND COALESCE((to_jsonb(k)->>'conenforced')::boolean,true)
                   AND NOT k.condeferrable AND NOT k.condeferred AS enforced,
               k.contype <> 'f' OR (
                   EXISTS (
                       SELECT 1 FROM pg_class parent
                        WHERE parent.oid = k.confrelid AND parent.relnamespace = current_schema()::regnamespace
                   )
                   AND (SELECT count(*) = 4 AND bool_and(t.tgenabled = 'O')
                          FROM pg_trigger t WHERE t.tgconstraint = k.oid)
               ) AS valid_reference
          FROM pg_constraint k WHERE k.conrelid = %s
        """,
        (oid,), connection=conn,
    ).rows
    # PostgreSQL 18 stores dedicated NOT NULL constraints. Check their
    # enforcement above while checking nullability on the columns on all majors.
    if any(not row["enforced"] or not row["valid_reference"] for row in constraints) or sorted(
        row["definition"] for row in constraints if row["contype"] != "n"
    ) != sorted(_CONSTRAINTS[name]):
        raise ValueError(_INVALID)

    indexes = backend.execute(
        """
        SELECT pg_get_indexdef(i.indexrelid) AS definition,
               i.indisvalid AND i.indisready AND i.indislive AND i.indimmediate AS active
          FROM pg_index i WHERE i.indrelid = %s
        """,
        (oid,), connection=conn,
    ).rows
    expected_indexes = {
        f"CREATE {'UNIQUE ' if unique else ''}INDEX {index} ON {table['qualified_name']} USING btree ({columns})"
        for index, unique, columns in _INDEXES[name]
    }
    if {row["definition"] for row in indexes} != expected_indexes or any(not row["active"] for row in indexes):
        raise ValueError(_INVALID)


def _require_policy(backend: Any, conn: Any, table: dict[str, Any]) -> None:
    name = table["name"]
    policy = backend.execute(
        """
        SELECT p.oid, p.polname, p.polcmd, p.polpermissive, p.polroles::text AS roles,
               NOT EXISTS (
                   SELECT 1 FROM pg_depend d
                   LEFT JOIN pg_class relation
                     ON d.refclassid = 'pg_class'::regclass AND d.refobjid = relation.oid
                  WHERE d.classid = 'pg_policy'::regclass AND d.objid = p.oid
                    AND (
                        relation.relnamespace IS DISTINCT FROM current_schema()::regnamespace
                        OR relation.relname NOT IN (
                            'shared_workspace_chat_threads', 'shared_workspace_chat_requests',
                            'conversations', 'messages'
                        )
                    )
               ) AS local_dependencies
          FROM pg_policy p WHERE p.polrelid = %s
        """,
        (table["oid"],), connection=conn,
    ).rows
    if len(policy) != 1:
        raise ValueError(_INVALID)
    row = policy[0]
    if (
        row["polname"] != f"{name}_tenant_isolation" or row["polcmd"] != "*"
        or not row["polpermissive"] or row["roles"] != "{0}" or not row["local_dependencies"]
    ):
        raise ValueError(_INVALID)
    # Avoid the pg_policies view: deparsing unrelated policies can lock a
    # separate content backend's tables during concurrent initialization.
    expressions = backend.execute(
        "SELECT pg_get_expr(polqual, polrelid) AS qual, pg_get_expr(polwithcheck, polrelid) AS check_expr "
        "FROM pg_policy WHERE oid = %s",
        (row["oid"],), connection=conn,
    ).first
    canonical = " ".join(_POLICIES[name].split())
    if expressions is None or any(
        " ".join((expressions[key] or "").split()) != canonical for key in ("qual", "check_expr")
    ):
        raise ValueError(_INVALID)


def _require_guard(backend: Any, conn: Any, table: dict[str, Any], *, required: bool) -> None:
    triggers = backend.execute(
        """
        SELECT t.tgname, p.prosrc,
               t.tgtype = 19 AND t.tgenabled = 'O' AND t.tgnargs = 0
                   AND t.tgattr::text = '' AND t.tgqual IS NULL AND t.tgconstraint = 0
                   AND t.tgnewtable IS NULL AND t.tgoldtable IS NULL
                   AND p.proname = 'shared_chat_request_admission_identity'
                   AND p.pronamespace = current_schema()::regnamespace
                   AND p.pronargs = 0 AND p.prorettype = 'trigger'::regtype
                   AND NOT p.prosecdef AND p.proconfig IS NULL AND lang.lanname = 'plpgsql' AS active
          FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid
          JOIN pg_language lang ON lang.oid = p.prolang
         WHERE t.tgrelid = %s AND NOT t.tgisinternal
        """,
        (table["oid"],), connection=conn,
    ).rows
    if required:
        if len(triggers) != 1 or not triggers[0]["active"] or triggers[0]["tgname"] != _GUARD:
            raise ValueError(_INVALID)
        if " ".join(triggers[0]["prosrc"].split()) != " ".join(_GUARD_BODY.split()):
            raise ValueError(_INVALID)
    elif triggers:
        raise ValueError(_INVALID)


def require_shared_chat_catalog_postgres(
    backend: Any, conn: Any, *, version: int, require_admission: bool = False,
) -> None:
    """Qualify existing v61 or admission-bearing shared chat tables in the caller's transaction."""
    related = backend.execute(_RELATIONS_SQL, connection=conn).rows
    guards = backend.execute(
        "SELECT count(*) FROM pg_proc WHERE proname = %s AND pronamespace = current_schema()::regnamespace",
        (_GUARD,), connection=conn,
    ).scalar
    if not related and not guards and version < 61 and not require_admission:
        return
    if guards != int(require_admission):
        raise ValueError(_INVALID)
    expected_indexes = {item[0] for indexes in _INDEXES.values() for item in indexes if not item[1]}
    if {row["name"] for row in related} != {*_COLUMNS, *expected_indexes} or any(
        not row["in_schema"] or not row["visible"] or row["relpersistence"] != "p" for row in related
    ):
        raise ValueError(_INVALID)
    tables = {row["name"]: row for row in related if row["name"] in _COLUMNS}
    if any(
        row["relkind"] != "r" or row["inherited"] or row["typed_relation"]
        or not row["relrowsecurity"] or not row["relforcerowsecurity"]
        for row in tables.values()
    ):
        raise ValueError(_INVALID)
    backend.execute(
        "LOCK TABLE shared_workspace_chat_threads, shared_workspace_chat_requests IN ACCESS SHARE MODE",
        connection=conn,
    )
    if (
        backend.execute("SELECT current_setting('session_replication_role')", connection=conn).scalar != "origin"
        or sorted(backend.execute(_RELATIONS_SQL, connection=conn).rows, key=lambda row: row["name"])
        != sorted(related, key=lambda row: row["name"])
    ):
        raise ValueError(_INVALID)
    for table in tables.values():
        _require_table_shape(backend, conn, table, require_admission=require_admission)
        _require_policy(backend, conn, table)
        _require_guard(backend, conn, table, required=require_admission and table["name"] == _REQUESTS)


def migrate_shared_chat_admission_postgres(backend: Any, conn: Any) -> None:
    """Add the immutable original field and qualify it before the caller advances its marker."""
    require_shared_chat_catalog_postgres(backend, conn, version=61)
    backend.execute("ALTER TABLE shared_workspace_chat_requests ADD COLUMN chat_admission_json TEXT", connection=conn)
    backend.execute(
        f"CREATE FUNCTION shared_chat_request_admission_identity() RETURNS trigger "
        f"LANGUAGE plpgsql AS $shared_admission${_GUARD_BODY}$shared_admission$",
        connection=conn,
    )
    backend.execute(
        "CREATE TRIGGER shared_chat_request_admission_identity BEFORE UPDATE ON shared_workspace_chat_requests "
        "FOR EACH ROW EXECUTE FUNCTION shared_chat_request_admission_identity()",
        connection=conn,
    )
    require_shared_chat_catalog_postgres(backend, conn, version=61, require_admission=True)
