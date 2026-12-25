
# PostgreSQL Content Migration Guide

This guide covers the PostgreSQL ChaChaNotes schema upgrade and the separate
offline SQLite-to-PostgreSQL copy for Media. The bulk importer
(`migration_tools.py`) also has analytics and workflow targets. It does not
support copying a normal ChaChaNotes database with cyclic foreign keys. Keep
the SQLite original intact; the in-place SQLite schema upgrade is not an
engine conversion.

## Prerequisites

- Back up each user's content and ChaChaNotes databases, the configured workflows database, and `Databases/Analytics.db`.
- Install PostgreSQL and ensure the target database is accessible (local host or remote).
- Install the Python dependency `psycopg` (listed under pyproject extras, e.g., `.[multiplayer]`). For convenience use the binary extra:
  - pip install "psycopg[binary]"
- Stop the API and workers that write to the source or target. Prepare the target PostgreSQL
  schemas in maintenance. Run the ChaChaNotes schema upgrade as its owner, not as the restricted
  runtime role, as described below.
- Prepare Media separately using the application's `DB_Manager.create_media_database` initializer
  with the PostgreSQL content configuration pointed at the target and the Media schema owner.
  Verify the Media tables and constraints exist before copying. The policy installer below does
  not create them, and the bulk copier expects them to exist.

`USER_DB_BASE_DIR` is defined in `tldw_Server_API.app.core.config` (defaults to `Databases/user_databases/` under the project root). Override via environment variable or `Config_Files/config.txt` as needed.
Replace `<content-db>.db` with your configured per-user content DB filename in the examples below.

### ChaChaNotes schema upgrade with a separate runtime role

PostgreSQL schema 98 and SQLite schema 92 converge the Chat and dev workspace catalogs,
including installations already on dev's Workspace tool revision schema. The upgrade retains
Chat history, existing order values, Document Workspace links, and Study and Persona conversion
receipts. It does not infer insertion order for older messages. Keep a verified pre-upgrade backup.
To roll back, restore it into a separate target rather than reopening the upgraded database
with an older binary. See
[Database Migrations](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Database_Migrations.md#chat-and-document-workspace-catalog-upgrade).

With the API offline, run the repository's PostgreSQL policy installer
(`python -m Helper_Scripts.DB-Related.pg_apply_rls_policies --apply`) using the
maintenance shell configuration for the intended content database. This initializes or
upgrades both Prompt Studio and ChaChaNotes before applying row policies.
Use an authorized schema owner for every affected table, including any
existing Media claims publication tables. Check the configured target first:
`DATABASE_URL` takes precedence over the individual database settings for this
command. Do not depend on per-user API warm-up to upgrade the schema. Confirm
`SELECT version FROM db_schema_version WHERE schema_name = 'rag_char_chat_schema';`
returns the version this release expects before proceeding. That is
`_POSTGRES_SCHEMA_VERSION` in `ChaChaNotes_DB.py`, 110 when this guide was last updated.

If the API connects as a separate role, ChaChaNotes checks its tables each time it opens a
user's database and refuses to open when a grant below is missing. The two message grants are
checked only for a role that can read or write messages. The API process itself may still start,
so open Chat as the runtime role to confirm. As the owner, run these grants in the schema that
contains the ChaChaNotes tables, replacing `content_runtime` with the deployment's existing
runtime role. The first line needs the owner of the schema: by default the database owner if
the database was created on PostgreSQL 15 or later, and usually a superuser otherwise. Anyone
else may get only a warning, and the grant is not made. Repeating a grant the role already has is harmless:

```sql
GRANT USAGE ON SCHEMA public TO content_runtime;
GRANT SELECT ON db_schema_version, conversations, message_metadata, ingestion_sink_receipts TO content_runtime;
GRANT SELECT (id, client_id) ON messages TO content_runtime;
GRANT SELECT ON message_insertion_order TO content_runtime;
GRANT SELECT ON notes, note_attachments, note_studio_documents, moodboards, moodboard_notes TO content_runtime;
GRANT SELECT ON note_tasks, note_task_scope_authority, note_task_reconciliation_state TO content_runtime;
GRANT SELECT ON task_note_projections, task_projection_drifts, task_events, task_event_read_state TO content_runtime;
GRANT SELECT ON note_semantic_index_configs, note_semantic_generations, note_semantic_note_state TO content_runtime;
GRANT SELECT ON note_semantic_chunks, note_semantic_work, note_semantic_obsolete_vectors TO content_runtime;
GRANT SELECT ON note_semantic_operation_receipts, skill_registry TO content_runtime;
GRANT SELECT ON chat_dictionaries, dictionary_entries TO content_runtime;
GRANT SELECT ON dictionary_transform_activity, dictionary_version_history TO content_runtime;
GRANT SELECT ON persona_sessions, persona_session_transcripts TO content_runtime;
GRANT SELECT ON generation_jobs, user_prompts, user_prompt_configs, generated_documents TO content_runtime;
```

A role that writes Chat messages or runs ingestion sources also needs the grants below.
ChaChaNotes does not open for a role that can insert messages without the first two:

```sql
GRANT INSERT (message_id) ON message_insertion_order TO content_runtime;
GRANT USAGE ON SEQUENCE message_insertion_order_sequence_seq TO content_runtime;
GRANT INSERT, UPDATE ON message_metadata TO content_runtime;
GRANT INSERT, UPDATE, DELETE ON ingestion_sink_receipts TO content_runtime;
```

These lists cover opening ChaChaNotes, message order, message metadata and ingestion receipts. Keep the
role's existing grants for every other feature it uses. Features that write to other tables,
such as the semantic note index, need their own write grants.

ChaChaNotes readiness takes `ACCESS SHARE` locks on all four document generator
tables even when the role does not run generation jobs. The table-level
`SELECT` grant permits those locks; it does not grant writes or bypass row
policies. Grant document writes and any sequence access separately only to roles
that perform those operations.

Grant only the `SELECT` permissions for a read-only role. Writers must also retain their existing
permission to select and lock their conversation rows. If Document Workspace is enabled, verify
that the runtime can read and write its own rows in `document_chat_links`. Keep forced row-level
security enabled on the ledger, link table, and document generator tables. Do not grant access to
`PUBLIC`, or give the runtime role migration version writes or schema ownership. Check startup
and a Chat write as the runtime role before restoring traffic.

## Step 1 - Prepare connection details

Collect the PostgreSQL host, port, database, and credentials authorized for the
offline copy. These map to the import CLI arguments. The importer deletes existing
rows and updates sequences; its permissions are different from the API runtime
grants above. It does not establish per-tenant ChaChaNotes session context. Use it
only for an offline target where the configured maintenance login is already
authorized for the copy. Do not disable row policies or broaden the API login to
make the import work.

```bash
export PGHOST=localhost
export PGPORT=5432
export PGDATABASE=tldw_content
export PGUSER=tldw_migration
export PGPASSWORD='<migration password>'
```

## Step 2 - Run the migration utility

### Media copy

For the Media-only copy, pass the source file as `--content-sqlite`. Do not
pass `--chacha-sqlite` for a standard installation: the generic importer
rejects cyclic table dependencies such as the references between
conversations and messages. If the importer rejects the Media source schema,
stop and retain the source. Do not remove tables or constraints to force it.

The example imports one source into a dedicated target. Do not repeat it for
multiple users against the same target: the next copy can delete rows loaded
by the previous one. The CLI's `--user-id` filter only scopes tables with a
`user_id` column; it is not a complete multi-tenant import procedure.

```bash
user_path="${USER_DB_BASE_DIR:?set the source DB directory}/${MIGRATION_USER_ID:?set the source user ID}"
content_db="${user_path}/${CONTENT_DB_NAME:?set the source content DB filename}"
if [ ! -r "$content_db" ]; then
  echo "Error: the source content database must be readable." >&2
  exit 1
fi

python -m tldw_Server_API.app.core.DB_Management.migration_tools \
  --content-sqlite "$content_db" \
  --pg-host "$PGHOST" \
  --pg-port "$PGPORT" \
  --pg-database "$PGDATABASE" \
  --pg-user "$PGUSER" \
  --pg-password "$PGPASSWORD" \
  --skip-table db_schema_version \
  --skip-table schema_version \
  --batch-size 500
```

The generic importer discovers SQLite tables, copies rows in dependency order, and synchronizes
PostgreSQL sequences. Use `--skip-table <table_name>` to omit auxiliary tables such as large logs.
Keep the schema-version tables excluded: source SQLite versions are not PostgreSQL migration
receipts. Keep the target's migration records and verify its schema versions again after copying.

### Optional all-owner workflow copy

Set `WORKFLOWS_SQLITE` to the source file containing the workflow history for every owner you
intend to keep. Check `[Database] workflows_path` in the source installation. Its default is
`<USER_DB_BASE_DIR>/<single-user-id>/workflows/workflows.db`. Run this import once. Each import
replaces workflow records for all owners, so multiple per-user workflow files cannot be merged
by running this command successively.
The CLI rejects `--user-id` together with `--workflows-sqlite` before writing to any destination,
including other databases selected in the same command.

```bash
python -m tldw_Server_API.app.core.DB_Management.migration_tools \
  --workflows-sqlite "${WORKFLOWS_SQLITE:?set WORKFLOWS_SQLITE to the verified workflow source}" \
  --pg-host "$PGHOST" --pg-port "$PGPORT" --pg-database "$PGDATABASE" \
  --pg-user "$PGUSER" --pg-password "$PGPASSWORD"
```

The workflow importer validates one SQLite snapshot and locks the destination tables against
concurrent writers while replacing all owners' workflow data. It copies
definitions, runs, step runs, events, artifacts, step attempts, research waits, and the webhook
dead-letter queue. A source that predates the attempt, wait, or delivery tables supplies empty
history for those tables. The importer preserves recorded per-run event counters and raises them
to cover retained events. It also advances PostgreSQL's workflow, event, and delivery ID sequences
past imported IDs and preserves higher destination allocations.

The replacement and sequence updates commit together. A failed import rolls back both. After a
successful copy the CLI reports the definition and run counts. Repeating it restores the SQLite
snapshot, including the original wait and delivery statuses.

## Step 3 - Validate the migration

- Compare row counts between SQLite and PostgreSQL:

  ```sql
  -- Run in psql
  SELECT COUNT(*) FROM media;
  SELECT COUNT(*) FROM claims;
  -- Only if you imported workflows:
  SELECT COUNT(*) FROM workflow_runs;
  SELECT COUNT(*) FROM workflow_step_runs;
  ```

  ```bash
  sqlite3 "$content_db" 'SELECT COUNT(*) FROM media;'
  # Only if you imported workflows:
  sqlite3 "$WORKFLOWS_SQLITE" 'SELECT COUNT(*) FROM workflow_runs;'
  ```

- Before cutover, verify representative migrated records and their owners
  through the restricted runtime in the isolated target. The intended
  principal must see the records; a different tenant must not. Row counts
  alone cannot validate ownership or access.

- Run the dual-backend regression tests to ensure the application-level routines behave correctly (requires a Postgres instance with `POSTGRES_TEST_*` env vars):

  ```bash
  pytest tldw_Server_API/tests/DB_Management/test_media_postgres_support.py \
         tldw_Server_API/tests/DB_Management/test_media_postgres_migrations.py \
         tldw_Server_API/tests/RAG/test_analytics_backend.py \
         tldw_Server_API/tests/RAG/test_dual_backend_rag_flow.py \
         tldw_Server_API/tests/RAG/test_dual_backend_end_to_end.py \
         tldw_Server_API/tests/DB_Management/test_migration_tools.py \
         tldw_Server_API/tests/DB_Management/test_migration_cli_integration.py \
         tldw_Server_API/tests/Workflows/test_workflows_postgres_migrations.py \
         tldw_Server_API/tests/Workflows/test_dual_backend_workflows.py \
         tldw_Server_API/tests/Workflows/test_dual_backend_engine.py
  ```

- Optionally run the workload stress sweep after verifying parity:

  ```bash
  TLDW_WORKFLOW_STRESS=1 pytest -v tldw_Server_API/tests/Workflows/test_workflow_stress.py
  ```
  Latest run (2025-10-08) processed 250 concurrent runs with 1,000 step events per backend in under
  two minutes and finished with zero failures.


## Step 4 - Switch the application configuration

The backend switch is shared by the content stores; the Media-only copy does
not preserve Chats or Notes. Keep the SQLite deployment in place until all
required content and its owner-scoped access are verified on the new backend.

1. Configure the deployment's API runtime credentials in the service environment
   or `Config_Files/config.txt`. Do not launch the API from the import shell or
   inherit its `PGUSER`, `PGPASSWORD`, or migration DSN. Check any configured
   PostgreSQL connection strings as well as the individual fields. Replace or
   remove maintenance values in `TLDW_CONTENT_PG_DSN`, `TLDW_CONTENT_PG_*`, and
   `[Database] pg_connection_string`; these can override the fallback settings:

   ```bash
   export TLDW_CONTENT_DB_BACKEND=postgresql
   export TLDW_PG_HOST="${CONTENT_RUNTIME_PG_HOST:?set the API database host}"
   export TLDW_PG_PORT="${CONTENT_RUNTIME_PG_PORT:?set the API database port}"
   export TLDW_PG_DATABASE="${CONTENT_RUNTIME_PG_DATABASE:?set the API database name}"
   export TLDW_PG_USER="${CONTENT_RUNTIME_PG_USER:?set the API runtime login}"
   export TLDW_PG_PASSWORD="${CONTENT_RUNTIME_PG_PASSWORD:?set the API runtime password}"
   # Optional overrides for workflow connection pooling
    export TLDW_WORKFLOW_DB_POOL_SIZE=15
    export TLDW_WORKFLOW_DB_MAX_OVERFLOW=30
    export TLDW_WORKFLOW_DB_TIMEOUT=30
   ```

2. Retain the original SQLite files and backups until the cutover and rollback
   procedure have been verified.

3. Restart the API/frontend stack. On startup the service should log that it is using PostgreSQL for
   Media, ChaChaNotes, Analytics, and Workflows. Monitor `/api/v1/workflows/status` to ensure the
   runtime heartbeat updates and that queue depth drops as pending runs are processed.

### Upgrading a shared Media database

When schema migration and serving use separate PostgreSQL roles, stop the old Media API and
workers before applying this update. Open the Media database once with the updated server code
and its content schema-owner role. This installs the `media_tombstone_update` policy alongside
`media_visibility_access`. Then restart the API and workers with their regular serving role.
The serving role checks the policy catalog on open. It can now soft-delete an authorized source
while ordinary reads continue to hide deleted sources.

## Troubleshooting

- **Foreign-key errors during copy** - verify the target tables and constraints
  were created during maintenance before copying.
- **Sequence mismatch** - the workflow importer synchronizes the owned sequences for `workflows.id`,
  `workflow_events.event_id`, and `workflow_webhook_dlq.id` in the import transaction. If a custom
  sequence limit prevents the next allocation, correct the limit and retry the import.
- **Large datasets** - increase `--batch-size` (default 500) to improve throughput, or run per
  database to isolate issues.
- **Workflow runtime lag** - confirm the connection pool overrides above are applied and check
  `pg_stat_activity` for sessions waiting on locks. Enable the stress suite with reduced batch size
  (set `TLDW_WORKFLOW_STRESS_BATCH=25`) to reproduce issues under controlled load.

## Migrating evaluations

Run the CLI with `--evaluations-sqlite /path/to/evaluations.db` and the PostgreSQL connection
options above. Supply one complete source for the destination tables. Each run replaces the
selected evaluation tables, so running it once per user against a shared destination would
replace the preceding user's import. The CLI rejects `--user-id` with evaluations because
runs, datasets, and other evaluation tables have no ownership column that scopes every row.

The migration copies one SQLite snapshot, including unified parent links, soft-delete timestamps,
rate-limit settings, and webhook delivery history. Internally generated v5 rows that lack a
storage ID use their existing public evaluation ID. The SQLite schema-version ledger stays in
the source. Unknown tables, columns, or newer ledger versions produce a diagnostic, and a
failed import rolls back changes to the destination. Optional SQLite-only service tables
such as `rate_limit_tracking` and `daily_usage` must be retained separately if present.
Use `--skip-table` to explicitly omit a table and leave its destination rows in place.
A referenced row must still be available to satisfy destination constraints.

## Next steps

- Update deployment scripts to point at PostgreSQL hosts.
- Configure backups for the new PostgreSQL databases.
- Remove legacy cron jobs or tooling that assumed SQLite file copies.
- Add the workflow stress sweep (`TLDW_WORKFLOW_STRESS=1`) to nightly CI or a staging cron job to
  detect regressions early.
