"""PostgreSQL schema ownership for canonical workspace sharing tables."""

from __future__ import annotations

from typing import Any

POSTGRES_SHARING_SCHEMA_STATEMENTS = [
    (
        """
        CREATE TABLE IF NOT EXISTS shared_workspaces (
            id SERIAL PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            owner_user_id INTEGER NOT NULL REFERENCES users(id),
            share_scope_type TEXT NOT NULL DEFAULT 'team',
            share_scope_id INTEGER NOT NULL,
            access_level TEXT NOT NULL DEFAULT 'view_chat',
            allow_clone BOOLEAN NOT NULL DEFAULT TRUE,
            created_by INTEGER NOT NULL REFERENCES users(id),
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            revoked_at TIMESTAMPTZ,
            CONSTRAINT ck_shared_workspaces_scope_type
                CHECK (share_scope_type IN ('team', 'org', 'token')),
            CONSTRAINT ck_shared_workspaces_access_level
                CHECK (access_level IN ('view_chat', 'view_chat_add', 'full_edit'))
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_shared_ws_owner "
        "ON shared_workspaces(owner_user_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_shared_ws_scope "
        "ON shared_workspaces(share_scope_type, share_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS share_tokens (
            id SERIAL PRIMARY KEY,
            token_hash TEXT UNIQUE NOT NULL,
            token_prefix TEXT NOT NULL,
            resource_type TEXT NOT NULL,
            resource_id TEXT NOT NULL,
            owner_user_id INTEGER NOT NULL REFERENCES users(id),
            access_level TEXT NOT NULL DEFAULT 'view_chat',
            allow_clone BOOLEAN NOT NULL DEFAULT TRUE,
            password_hash TEXT,
            max_uses INTEGER,
            use_count INTEGER NOT NULL DEFAULT 0,
            expires_at TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            revoked_at TIMESTAMPTZ,
            CONSTRAINT ck_share_tokens_resource_type
                CHECK (resource_type IN ('chatbook', 'workspace', 'prototype_workspace'))
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_share_tokens_prefix ON share_tokens(token_prefix)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_share_tokens_owner ON share_tokens(owner_user_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_share_tokens_resource "
        "ON share_tokens(resource_type, resource_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS share_audit_log (
            id SERIAL PRIMARY KEY,
            event_type TEXT NOT NULL,
            actor_user_id INTEGER,
            resource_type TEXT NOT NULL,
            resource_id TEXT NOT NULL,
            owner_user_id INTEGER NOT NULL,
            share_id INTEGER,
            token_id INTEGER,
            metadata_json TEXT DEFAULT '{}',
            ip_address TEXT,
            user_agent TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_share_audit_created ON share_audit_log(created_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_share_audit_owner ON share_audit_log(owner_user_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS sharing_config (
            id SERIAL PRIMARY KEY,
            scope_type TEXT NOT NULL DEFAULT 'global',
            scope_id INTEGER,
            config_key TEXT NOT NULL,
            config_value TEXT NOT NULL,
            updated_by INTEGER,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT ck_sharing_config_scope_type
                CHECK (scope_type IN ('global', 'org', 'team')),
            CONSTRAINT uq_sharing_config_scope_key
                UNIQUE (scope_type, scope_id, config_key)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS share_token_recipients (
            recipient_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            token_id INTEGER NOT NULL REFERENCES share_tokens(id) ON DELETE CASCADE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (recipient_user_id, token_id)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_share_token_recipients_token ON share_token_recipients(token_id)", ()),
]

_SHARING_CHECK_CONSTRAINTS_SQL = """
WITH sharing_check_constraints AS (
    SELECT
        c.conname AS constraint_name,
        c.convalidated AS is_validated,
        replace(
            regexp_replace(
                lower(
                    regexp_replace(
                        pg_get_constraintdef(c.oid),
                        $sql_literal$'(?:''|[^'])*'$sql_literal$,
                        '?',
                        'g'
                    )
                ),
                '[[:space:]()]',
                '',
                'g'
            ),
            '::text',
            ''
        ) AS normalized_structure,
        ARRAY(
            SELECT captured[1]
            FROM regexp_matches(
                pg_get_constraintdef(c.oid),
                $sql_literal$'((?:''|[^'])*)'$sql_literal$,
                'g'
            ) WITH ORDINALITY AS extracted(captured, position)
            ORDER BY position
        ) AS literal_values
    FROM pg_constraint c
    JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = current_schema()
      AND t.relname = $1
      AND (
          c.conname = $2
          OR (
              c.contype = 'c'
              AND EXISTS (
                  SELECT 1
                  FROM unnest(c.conkey) AS constrained_column(attnum)
                  JOIN pg_attribute a
                    ON a.attrelid = c.conrelid
                   AND a.attnum = constrained_column.attnum
                  WHERE a.attname = $3
                    AND NOT a.attisdropped
              )
          )
      )
)
SELECT constraint_name, is_validated, normalized_structure, literal_values
FROM sharing_check_constraints
ORDER BY constraint_name
"""

_CANONICAL_RESOURCE_TYPE_CONSTRAINT = "ck_share_tokens_resource_type"
_STALE_RESOURCE_TYPE_SIGNATURES: set[tuple[str, tuple[str, ...]]] = {
    (
        "checkresource_type=anyarray[?,?]",
        ("chatbook", "workspace"),
    ),
    (
        "checkresource_type=anyarray[?,?]",
        ("workspace", "chatbook"),
    ),
}
_ADD_CANONICAL_RESOURCE_TYPE_CONSTRAINT_SQL = """
ALTER TABLE share_tokens
ADD CONSTRAINT ck_share_tokens_resource_type
CHECK (resource_type IN ('chatbook', 'workspace', 'prototype_workspace'))
NOT VALID
"""
_VALIDATE_CANONICAL_RESOURCE_TYPE_CONSTRAINT_SQL = (
    "ALTER TABLE share_tokens "
    "VALIDATE CONSTRAINT ck_share_tokens_resource_type"
)
_SHARING_SCHEMA_LOCK_SQL = (
    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))"
)
_SHARING_SCHEMA_LOCK_NAME = "tldw:postgres-sharing-schema"


POSTGRES_SHARING_SCHEMA_ISSUES_SQL = """
WITH required_columns(table_name, column_name, data_type, is_nullable) AS (
    VALUES
        ('share_token_recipients', 'recipient_user_id', 'integer', 'NO'),
        ('share_token_recipients', 'token_id', 'integer', 'NO'),
        ('share_token_recipients', 'created_at', 'timestamp with time zone', 'NO'),
        ('shared_workspaces', 'id', 'integer', 'NO'),
        ('shared_workspaces', 'workspace_id', 'text', 'NO'),
        ('shared_workspaces', 'owner_user_id', 'integer', 'NO'),
        ('shared_workspaces', 'share_scope_type', 'text', 'NO'),
        ('shared_workspaces', 'share_scope_id', 'integer', 'NO'),
        ('shared_workspaces', 'access_level', 'text', 'NO'),
        ('shared_workspaces', 'allow_clone', 'boolean', 'NO'),
        ('shared_workspaces', 'created_by', 'integer', 'NO'),
        ('shared_workspaces', 'created_at', 'timestamp with time zone', 'YES'),
        ('shared_workspaces', 'updated_at', 'timestamp with time zone', 'YES'),
        ('shared_workspaces', 'revoked_at', 'timestamp with time zone', 'YES'),
        ('share_tokens', 'id', 'integer', 'NO'),
        ('share_tokens', 'token_hash', 'text', 'NO'),
        ('share_tokens', 'token_prefix', 'text', 'NO'),
        ('share_tokens', 'resource_type', 'text', 'NO'),
        ('share_tokens', 'resource_id', 'text', 'NO'),
        ('share_tokens', 'owner_user_id', 'integer', 'NO'),
        ('share_tokens', 'access_level', 'text', 'NO'),
        ('share_tokens', 'allow_clone', 'boolean', 'NO'),
        ('share_tokens', 'password_hash', 'text', 'YES'),
        ('share_tokens', 'max_uses', 'integer', 'YES'),
        ('share_tokens', 'use_count', 'integer', 'NO'),
        ('share_tokens', 'expires_at', 'text', 'YES'),
        ('share_tokens', 'created_at', 'timestamp with time zone', 'YES'),
        ('share_tokens', 'revoked_at', 'timestamp with time zone', 'YES'),
        ('share_audit_log', 'id', 'integer', 'NO'),
        ('share_audit_log', 'event_type', 'text', 'NO'),
        ('share_audit_log', 'actor_user_id', 'integer', 'YES'),
        ('share_audit_log', 'resource_type', 'text', 'NO'),
        ('share_audit_log', 'resource_id', 'text', 'NO'),
        ('share_audit_log', 'owner_user_id', 'integer', 'NO'),
        ('share_audit_log', 'share_id', 'integer', 'YES'),
        ('share_audit_log', 'token_id', 'integer', 'YES'),
        ('share_audit_log', 'metadata_json', 'text', 'YES'),
        ('share_audit_log', 'ip_address', 'text', 'YES'),
        ('share_audit_log', 'user_agent', 'text', 'YES'),
        ('share_audit_log', 'created_at', 'timestamp with time zone', 'YES'),
        ('sharing_config', 'id', 'integer', 'NO'),
        ('sharing_config', 'scope_type', 'text', 'NO'),
        ('sharing_config', 'scope_id', 'integer', 'YES'),
        ('sharing_config', 'config_key', 'text', 'NO'),
        ('sharing_config', 'config_value', 'text', 'NO'),
        ('sharing_config', 'updated_by', 'integer', 'YES'),
        ('sharing_config', 'updated_at', 'timestamp with time zone', 'YES')
),
required_defaults(table_name, column_name, default_fragment) AS (
    VALUES
        ('shared_workspaces', 'id', 'nextval('),
        ('shared_workspaces', 'share_scope_type', 'team'),
        ('shared_workspaces', 'access_level', 'view_chat'),
        ('shared_workspaces', 'allow_clone', 'true'),
        ('shared_workspaces', 'created_at', 'current_timestamp'),
        ('shared_workspaces', 'updated_at', 'current_timestamp'),
        ('share_tokens', 'id', 'nextval('),
        ('share_tokens', 'access_level', 'view_chat'),
        ('share_tokens', 'allow_clone', 'true'),
        ('share_tokens', 'use_count', '0'),
        ('share_tokens', 'created_at', 'current_timestamp'),
        ('share_audit_log', 'id', 'nextval('),
        ('share_audit_log', 'metadata_json', '{}'),
        ('share_audit_log', 'created_at', 'current_timestamp'),
        ('sharing_config', 'id', 'nextval('),
        ('sharing_config', 'scope_type', 'global'),
        ('sharing_config', 'updated_at', 'current_timestamp')
),
required_constraints(table_name, constraint_name, definition_fragment) AS (
    VALUES
        ('share_token_recipients', 'share_token_recipients_pkey', 'primarykey(recipient_user_id,token_id)'),
        ('share_token_recipients', 'share_token_recipients_recipient_user_id_fkey', 'foreignkey(recipient_user_id)'),
        ('share_token_recipients', 'share_token_recipients_token_id_fkey', 'foreignkey(token_id)'),
        ('shared_workspaces', 'shared_workspaces_pkey', 'primarykey(id)'),
        ('shared_workspaces', 'shared_workspaces_owner_user_id_fkey', 'foreignkey(owner_user_id)'),
        ('shared_workspaces', 'shared_workspaces_created_by_fkey', 'foreignkey(created_by)'),
        ('shared_workspaces', 'ck_shared_workspaces_scope_type', NULL),
        ('shared_workspaces', 'ck_shared_workspaces_access_level', NULL),
        ('share_tokens', 'share_tokens_pkey', 'primarykey(id)'),
        ('share_tokens', 'share_tokens_token_hash_key', 'unique(token_hash)'),
        ('share_tokens', 'share_tokens_owner_user_id_fkey', 'foreignkey(owner_user_id)'),
        ('share_tokens', 'ck_share_tokens_resource_type', NULL),
        ('share_audit_log', 'share_audit_log_pkey', 'primarykey(id)'),
        ('sharing_config', 'sharing_config_pkey', 'primarykey(id)'),
        ('sharing_config', 'ck_sharing_config_scope_type', NULL),
        (
            'sharing_config',
            'uq_sharing_config_scope_key',
            'unique(scope_type,scope_id,config_key)'
        )
),
required_check_constraints(
    table_name,
    constraint_name,
    normalized_structure,
    literal_values
) AS (
    VALUES
        (
            'shared_workspaces',
            'ck_shared_workspaces_scope_type',
            'checkshare_scope_type=anyarray[?,?,?]',
            ARRAY['team', 'org', 'token']::TEXT[]
        ),
        (
            'shared_workspaces',
            'ck_shared_workspaces_access_level',
            'checkaccess_level=anyarray[?,?,?]',
            ARRAY['view_chat', 'view_chat_add', 'full_edit']::TEXT[]
        ),
        (
            'share_tokens',
            'ck_share_tokens_resource_type',
            'checkresource_type=anyarray[?,?,?]',
            ARRAY['chatbook', 'workspace', 'prototype_workspace']::TEXT[]
        ),
        (
            'sharing_config',
            'ck_sharing_config_scope_type',
            'checkscope_type=anyarray[?,?,?]',
            ARRAY['global', 'org', 'team']::TEXT[]
        )
),
required_indexes(
    table_name,
    index_name,
    key_fragment,
    is_unique,
    predicate_fragment
) AS (
    VALUES
        ('share_token_recipients', 'idx_share_token_recipients_token', 'token_id', FALSE, NULL),
        (
            'shared_workspaces',
            'uq_shared_workspaces_scope',
            'workspace_id,owner_user_id,share_scope_type,share_scope_id',
            TRUE,
            '((revoked_atISNULL)OR(share_scope_type=''token''::text))'
        ),
        ('shared_workspaces', 'idx_shared_ws_owner', 'owner_user_id', FALSE, NULL),
        (
            'shared_workspaces',
            'idx_shared_ws_scope',
            'share_scope_type,share_scope_id',
            FALSE,
            NULL
        ),
        ('share_tokens', 'idx_share_tokens_prefix', 'token_prefix', FALSE, NULL),
        ('share_tokens', 'idx_share_tokens_owner', 'owner_user_id', FALSE, NULL),
        (
            'share_tokens',
            'idx_share_tokens_resource',
            'resource_type,resource_id',
            FALSE,
            NULL
        ),
        ('share_audit_log', 'idx_share_audit_created', 'created_at', FALSE, NULL),
        ('share_audit_log', 'idx_share_audit_owner', 'owner_user_id', FALSE, NULL),
        (
            'sharing_config',
            'uq_sharing_config_global_key',
            'scope_type,config_key',
            TRUE,
            '(scope_idISNULL)'
        )
),
index_catalog AS (
    SELECT
        i.tablename,
        i.indexname,
        regexp_replace(lower(i.indexdef), '[[:space:]"]', '', 'g') AS definition,
        -- Preserve quoted values such as 'token' when checking the predicate.
        regexp_replace(pg_get_expr(x.indpred, x.indrelid), '[[:space:]]', '', 'g') AS predicate,
        x.indisvalid,
        x.indisready
    FROM pg_indexes i
    JOIN pg_class ic ON ic.relname = i.indexname
    JOIN pg_namespace n ON n.oid = ic.relnamespace
    JOIN pg_index x ON x.indexrelid = ic.oid
    WHERE i.schemaname = current_schema()
      AND n.nspname = current_schema()
),
sharing_schema_issues(issue) AS (
    SELECT 'missing column ' || r.table_name || '.' || r.column_name
    FROM required_columns r
    WHERE NOT EXISTS (
        SELECT 1
        FROM information_schema.columns c
        WHERE c.table_schema = current_schema()
          AND c.table_name = r.table_name
          AND c.column_name = r.column_name
    )
    UNION ALL
    SELECT 'invalid column ' || r.table_name || '.' || r.column_name
    FROM required_columns r
    WHERE EXISTS (
        SELECT 1
        FROM information_schema.columns c
        WHERE c.table_schema = current_schema()
          AND c.table_name = r.table_name
          AND c.column_name = r.column_name
    )
      AND NOT EXISTS (
        SELECT 1
        FROM information_schema.columns c
        WHERE c.table_schema = current_schema()
          AND c.table_name = r.table_name
          AND c.column_name = r.column_name
          AND c.data_type = r.data_type
          AND c.is_nullable = r.is_nullable
    )
    UNION ALL
    SELECT 'invalid default ' || r.table_name || '.' || r.column_name
    FROM required_defaults r
    WHERE NOT EXISTS (
        SELECT 1
        FROM information_schema.columns c
        WHERE c.table_schema = current_schema()
          AND c.table_name = r.table_name
          AND c.column_name = r.column_name
          AND lower(COALESCE(c.column_default, '')) LIKE
              '%' || r.default_fragment || '%'
    )
    UNION ALL
    SELECT 'invalid constraint ' || r.table_name || '.' || r.constraint_name
    FROM required_constraints r
    WHERE NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE n.nspname = current_schema()
          AND t.relname = r.table_name
          AND c.conname = r.constraint_name
          AND c.convalidated
          AND (
              r.definition_fragment IS NULL
              OR regexp_replace(
                  lower(pg_get_constraintdef(c.oid)),
                  '[[:space:]"]',
                  '',
                  'g'
              ) LIKE '%' || r.definition_fragment || '%'
          )
    )
    UNION ALL
    SELECT 'invalid constraint ' || r.table_name || '.' || r.constraint_name
    FROM required_check_constraints r
    WHERE NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE n.nspname = current_schema()
          AND t.relname = r.table_name
          AND c.conname = r.constraint_name
          AND c.convalidated
          AND replace(
              regexp_replace(
                  lower(
                      regexp_replace(
                          pg_get_constraintdef(c.oid),
                          $sql_literal$'(?:''|[^'])*'$sql_literal$,
                          '?',
                          'g'
                      )
                  ),
                  '[[:space:]()]',
                  '',
                  'g'
              ),
              '::text',
              ''
          ) = r.normalized_structure
          AND ARRAY(
              SELECT captured[1]
              FROM regexp_matches(
                  pg_get_constraintdef(c.oid),
                  $sql_literal$'((?:''|[^'])*)'$sql_literal$,
                  'g'
              ) WITH ORDINALITY AS extracted(captured, position)
              ORDER BY position
          ) = r.literal_values
    )
    UNION ALL
    SELECT 'invalid constraint share_tokens.' || c.conname
    FROM pg_constraint c
    JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = current_schema()
      AND t.relname = 'share_tokens'
      AND c.contype = 'c'
      AND c.conname <> 'ck_share_tokens_resource_type'
      AND EXISTS (
          SELECT 1
          FROM unnest(c.conkey) AS constrained_column(attnum)
          JOIN pg_attribute a
            ON a.attrelid = c.conrelid
           AND a.attnum = constrained_column.attnum
          WHERE a.attname = 'resource_type'
            AND NOT a.attisdropped
      )
    UNION ALL
    SELECT 'missing or invalid index ' || r.table_name || '.' || r.index_name
    FROM required_indexes r
    WHERE NOT EXISTS (
        SELECT 1
        FROM index_catalog i
        WHERE i.tablename = r.table_name
          AND i.indexname = r.index_name
          AND i.indisvalid
          AND i.indisready
          AND i.definition LIKE '%(' || r.key_fragment || ')%'
          AND (NOT r.is_unique OR i.definition LIKE 'createuniqueindex%')
          AND i.predicate IS NOT DISTINCT FROM r.predicate_fragment
    )
)
SELECT DISTINCT issue
FROM sharing_schema_issues
ORDER BY issue
"""


async def _upgrade_sharing_keys(connection: Any) -> None:
    """Upgrade only the known all-history key. Keep token handles unique even after revocation."""
    if await connection.fetchval("""
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'shared_workspaces'::regclass
          AND conname = 'uq_shared_workspaces_scope'
          AND pg_get_constraintdef(oid) = 'UNIQUE (workspace_id, owner_user_id, share_scope_type, share_scope_id)'
    """):
        await connection.execute("ALTER TABLE shared_workspaces DROP CONSTRAINT uq_shared_workspaces_scope")
    await connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_shared_workspaces_scope
        ON shared_workspaces(workspace_id, owner_user_id, share_scope_type, share_scope_id)
        WHERE revoked_at IS NULL OR share_scope_type = 'token'
    """)
    if not await connection.fetchval("SELECT to_regclass('uq_sharing_config_global_key') IS NOT NULL"):
        await connection.execute("""
            DELETE FROM sharing_config WHERE id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY scope_type, config_key
                        ORDER BY updated_at DESC NULLS LAST, id DESC
                    ) AS position
                    FROM sharing_config WHERE scope_id IS NULL
                ) AS ranked WHERE position > 1
            )
        """)
        await connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS uq_sharing_config_global_key
            ON sharing_config(scope_type, config_key)
            WHERE scope_id IS NULL
        """)


async def apply_postgres_sharing_schema(pool: Any) -> None:
    """Apply every idempotent canonical sharing schema statement."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                _SHARING_SCHEMA_LOCK_SQL,
                _SHARING_SCHEMA_LOCK_NAME,
            )
            for sql, params in POSTGRES_SHARING_SCHEMA_STATEMENTS:
                await connection.execute(sql, *params)
            await _upgrade_sharing_keys(connection)
            await _repair_sharing_check(
                connection,
                "share_tokens",
                "resource_type",
                _CANONICAL_RESOURCE_TYPE_CONSTRAINT,
                _STALE_RESOURCE_TYPE_SIGNATURES,
                _ADD_CANONICAL_RESOURCE_TYPE_CONSTRAINT_SQL,
                _VALIDATE_CANONICAL_RESOURCE_TYPE_CONSTRAINT_SQL,
            )
            await _repair_sharing_check(
                connection,
                "shared_workspaces",
                "share_scope_type",
                "ck_shared_workspaces_scope_type",
                {("checkshare_scope_type=anyarray[?,?]", ("team", "org"))},
                "ALTER TABLE shared_workspaces ADD CONSTRAINT ck_shared_workspaces_scope_type "
                "CHECK (share_scope_type IN ('team', 'org', 'token'))",
            )


async def _repair_sharing_check(
    connection: Any,
    table: str,
    column: str,
    canonical: str,
    stale: set[tuple[str, tuple[str, ...]]],
    add: str,
    validate: str | None = None,
) -> None:
    """Replace recognized legacy checks while retaining unrelated constraints."""
    rows = await connection.fetch(_SHARING_CHECK_CONSTRAINTS_SQL, table, canonical, column)
    canonical_exists = False
    for row in rows:
        constraint_name = row.get("constraint_name")
        normalized_structure = row.get("normalized_structure")
        literal_values = row.get("literal_values")
        if (
            not isinstance(constraint_name, str)
            or not isinstance(normalized_structure, str)
            or not isinstance(literal_values, (list, tuple))
            or any(not isinstance(value, str) for value in literal_values)
        ):
            raise RuntimeError("Invalid PostgreSQL sharing constraint metadata")

        signature = (normalized_structure, tuple(literal_values))
        if signature in stale:
            await connection.execute(
                f"ALTER TABLE {_quote_postgres_identifier(table)} DROP CONSTRAINT "
                f"{_quote_postgres_identifier(constraint_name)}"
            )
            continue

        if constraint_name == canonical:
            canonical_exists = True

    if not canonical_exists:
        await connection.execute(add)
        if validate is not None:
            await connection.execute(validate)


def _quote_postgres_identifier(identifier: str) -> str:
    """Quote one catalog-provided PostgreSQL identifier."""
    if not identifier or "\x00" in identifier:
        raise RuntimeError("Invalid PostgreSQL sharing constraint identifier")
    return '"' + identifier.replace('"', '""') + '"'


async def postgres_sharing_schema_issues(pool: Any) -> list[str]:
    """Return canonical sharing schema contract violations from PostgreSQL."""
    rows = await pool.fetchall(POSTGRES_SHARING_SCHEMA_ISSUES_SQL, ())
    return [str(row["issue"]) for row in rows if row.get("issue")]


__all__ = [
    "apply_postgres_sharing_schema",
    "postgres_sharing_schema_issues",
]
