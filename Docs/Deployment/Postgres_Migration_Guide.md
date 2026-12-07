
# PostgreSQL Content Migration Guide

This document explains how to migrate existing SQLite content databases to PostgreSQL using the
built-in migration tooling (`migration_tools.py`). The script copies Media, analytics,
ChaChaNotes, **workflows**, and related metadata while preserving UUIDs, timestamps, and
soft-delete flags so you can switch the backend without re-ingesting content or re-running
workflow jobs.

## Prerequisites

- Back up each user's content and ChaChaNotes databases, the configured workflows database, and `Databases/Analytics.db`.
- Install PostgreSQL and ensure the target database is accessible (local host or remote).
- Install the Python dependency `psycopg` (listed under pyproject extras, e.g., `.[multiplayer]`). For convenience use the binary extra:
  - pip install "psycopg[binary]"
- Configure the server once against PostgreSQL so the schema exists. The easiest option is to set
  `TLDW_CONTENT_DB_BACKEND=postgresql` temporarily and start the API; it will create all tables and
  FTS artefacts, then shut the server down before migrating data.

`USER_DB_BASE_DIR` is defined in `tldw_Server_API.app.core.config` (defaults to `Databases/user_databases/` under the project root). Override via environment variable or `Config_Files/config.txt` as needed.
Replace `<content-db>.db` with your configured per-user content DB filename in the examples below.

## Step 1 - Prepare connection details

Collect the PostgreSQL host, port, database, username, and password. These map directly onto the
CLI arguments and `DatabaseConfig` fields inside the migration utility.

```bash
export PGHOST=localhost
export PGPORT=5432
export PGDATABASE=tldw_content
export PGUSER=tldw_user
export PGPASSWORD=super-secret
```

## Step 2 - Run the migration utility

Provide `--content-sqlite` for the main media database and optionally pass `--chacha-sqlite`
and `--analytics-sqlite` for notes and analytics. Run the shared workflow import once, after
the per-user loop. It replaces workflow data for all owners in the destination.

```bash
# Repeat per user_id (single-user installs typically use the fixed default user_id).
if [ -z "${USER_DB_BASE_DIR}" ]; then
  echo "Error: USER_DB_BASE_DIR is not set." >&2
  exit 1
fi
if [ ! -d "${USER_DB_BASE_DIR}" ]; then
  echo "Error: USER_DB_BASE_DIR (${USER_DB_BASE_DIR}) is not a directory." >&2
  exit 1
fi

for user_path in "${USER_DB_BASE_DIR}"/*; do
  [ -d "${user_path}" ] || { echo "Skipping non-directory entry: ${user_path}" >&2; continue; }
  user_id="$(basename "${user_path}")"
  CONTENT_DB_NAME="${CONTENT_DB_NAME:?set CONTENT_DB_NAME to your configured per-user content DB filename}"
  content_db="${user_path}/${CONTENT_DB_NAME}"
  chacha_db="${user_path}/ChaChaNotes.db"

  if [ ! -r "${content_db}" ]; then
    echo "Warning: missing or unreadable content DB for user ${user_id} (${content_db}). Skipping." >&2
    continue
  fi

  migration_args=(
    --content-sqlite "${content_db}"
    --user-id "${user_id}"
    --analytics-sqlite Databases/Analytics.db
    --pg-host "$PGHOST"
    --pg-port "$PGPORT"
    --pg-database "$PGDATABASE"
    --pg-user "$PGUSER"
    --pg-password "$PGPASSWORD"
    --batch-size 500
  )
  if [ -r "${chacha_db}" ]; then
    migration_args+=(--chacha-sqlite "${chacha_db}")
  else
    echo "Warning: missing or unreadable ChaChaNotes.db for user ${user_id} (${chacha_db}). Skipping." >&2
    continue
  fi

  python -m tldw_Server_API.app.core.DB_Management.migration_tools "${migration_args[@]}"
done
```

Set `WORKFLOWS_SQLITE` to the source file containing the workflow history for every owner you
intend to keep. Check `[Database] workflows_path` in the source installation. Its default is
`<USER_DB_BASE_DIR>/<single-user-id>/workflows/workflows.db`. Each import replaces the previous one,
so multiple per-user workflow files cannot be merged by running this command successively.
The CLI rejects `--user-id` together with `--workflows-sqlite` before writing to any destination,
including other databases selected in the same command.

```bash
python -m tldw_Server_API.app.core.DB_Management.migration_tools \
  --workflows-sqlite "${WORKFLOWS_SQLITE:?set WORKFLOWS_SQLITE to the verified workflow source}" \
  --pg-host "$PGHOST" --pg-port "$PGPORT" --pg-database "$PGDATABASE" \
  --pg-user "$PGUSER" --pg-password "$PGPASSWORD"
```

The workflow importer replaces all owners’ workflow data from one SQLite snapshot. It copies
definitions, runs, step runs, events, artifacts, step attempts, research waits, and the webhook
dead-letter queue. A source that predates the attempt, wait, or delivery tables supplies empty
history for those tables. The importer preserves recorded per-run event counters and raises them
to cover retained events. It also advances PostgreSQL’s workflow, event, and delivery ID sequences
past imported IDs and preserves higher destination allocations.

The replacement and sequence updates commit together. A failed import rolls back both. After a
successful copy the CLI reports the definition and run counts. Repeating it restores the SQLite
snapshot, including the original wait and delivery statuses.

The generic importer for content, notes, and analytics discovers SQLite tables, copies rows in
dependency order, and synchronizes PostgreSQL sequences. Use its `--skip-table <table_name>`
option to omit auxiliary tables such as large logs.

## Step 3 - Validate the migration

- Compare row counts between SQLite and PostgreSQL:

  ```sql
  -- Run in psql
  SELECT COUNT(*) FROM media;
  SELECT COUNT(*) FROM claims;
  SELECT COUNT(*) FROM workflow_runs;
  SELECT COUNT(*) FROM workflow_step_runs;
  ```

  ```bash
  for user_id in $(ls -1 "$USER_DB_BASE_DIR"); do
    [ -d "$USER_DB_BASE_DIR/$user_id" ] || continue
    echo "User $user_id:"
    sqlite3 "${USER_DB_BASE_DIR}/${user_id}/${CONTENT_DB_NAME}" 'SELECT COUNT(*) FROM media;'
  done
  sqlite3 "$WORKFLOWS_SQLITE" 'SELECT COUNT(*) FROM workflow_runs;'
  ```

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

1. Update environment variables or `Config_Files/config.txt`:

   ```bash
   export TLDW_CONTENT_DB_BACKEND=postgresql
   export TLDW_PG_HOST=$PGHOST
   export TLDW_PG_PORT=$PGPORT
   export TLDW_PG_DATABASE=$PGDATABASE
   export TLDW_PG_USER=$PGUSER
   export TLDW_PG_PASSWORD=$PGPASSWORD
   # Optional overrides for workflow connection pooling
    export TLDW_WORKFLOW_DB_POOL_SIZE=15
    export TLDW_WORKFLOW_DB_MAX_OVERFLOW=30
    export TLDW_WORKFLOW_DB_TIMEOUT=30
   ```

2. Remove or archive the old SQLite files once you are confident the migration succeeded.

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

- **Foreign-key errors during copy** - ensure the PostgreSQL schema was created by running the API
  once before migrating. The script expects tables and constraints to exist.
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
