Database Migrations Overview

This project maintains multiple logical databases with distinct migration registries:

- Media database
  - Registry: `schema_version` (single-row integer) and `schema_migrations` (for legacy tracking via the DatabaseMigrator).
  - Location: Managed primarily within the package-native `tldw_Server_API/app/core/DB_Management/media_db` package and the `db_migration.py` helper.
  - Backends: SQLite (default) and PostgreSQL (optional). PostgreSQL migrations are applied inline via helper methods on `MediaDatabase`.

- ChaChaNotes content database
  - Registry: `db_schema_version`, with the `rag_char_chat_schema` row.
  - Location: the backend-specific ordered steps in `DB_Management/chacha/migrations/` and the historical bootstrap ladder.

- Evaluations/Audit databases
  - Registry: `schema_version` and `migrations` tables for applied steps and verification.
  - Location: `migrations_v5_unified_evaluations.py` and `migrations_v6_audit_logging.py` maintain their own registries to reflect the independent lifecycle of these stores.

Why two registries?

- Content schema updates are tightly coupled to runtime application boot (for both SQLite and PostgreSQL) and often need inline verification (FTS, RLS policies). The single version integer plus inline checks keep the boot path fast and predictable.
- Evaluations/Audit introduce separate, self-contained features and may be operated as distinct databases. Their modules maintain a `migrations` history to aid exporting, auditing and verification tasks without coupling to content store versioning.

Guidance

- When changing the Media schema: update `MediaDatabase._CURRENT_SCHEMA_VERSION` and add the migration to the owning backend's catalog.
- When changing ChaChaNotes: advance the affected `CharactersRAGDB` version, append the step to its backend registry, and update the structure pins.
- When changing Evaluations/Audit schema: update the appropriate migration module and record the step in the module’s registry tables.
- Keep tests aligned with the registry logic: content tests should validate `schema_version` and FTS/RLS; evaluation tests should validate both `schema_version` and `migrations` integrity.

## ChaCha Sync message lookup

SQLite v104 and PostgreSQL v110 index the stable message ID in existing
`message_metadata.extra_json` rows. PostgreSQL also indexes message IDs in
byte order to find legacy conflict copies across database locales. The first
upgrade reads the existing rows to build indexes. It leaves the stored JSON,
attachments and Sync history unchanged. Run the PostgreSQL upgrade with the
migration role before opening the database with a DML-only runtime role.

## ChaCha Chat Macro linked ACP branch metadata

SQLite v105 and PostgreSQL v111 add nullable/defaulted linked ACP lifecycle
columns to `chat_macro_run_branches` (`execution_strategy`, `fallback_reason`,
`retention_intent`, `retention_source`, `acp_root_session_id`,
`acp_latest_session_id`, `acp_generation`, `acp_history_revision`,
`acp_history_status`, `acp_runtime_status`, `acp_active_receipt_id`,
`acp_cleanup_receipt_id`, and `acp_history_expires_at`). Existing rows retain
`acp_history_status = 'none'`, `acp_runtime_status = 'not_created'`, and zeroed
generation/revision counters; legacy `retained = true` rows are not promoted to
`saved`.

## SQLite migration transactions

The `python -m tldw_Server_API.app.core.DB_Management.migrate_db` CLI defaults
to the per-user SQLite Media DB. Set `TLDW_DB_PATH` or supply `--db-path PATH`
before the command to select a file. Run `migrate` on a fresh database to create
the current native Media schema. For existing Media files, the packaged catalog
starts with the version 22 to 23 upgrade. `status` and `verify` open the file
read-only and check the same schema family and supported version range. A
newer native schema version blocks migration even when the ledger lists an
older upgrade. Prompt Studio applies its own ordered schema files through its runtime.
The per-user path and SQLite content ownership follow [ADR-020](ADR/020-db-management-per-user-paths-and-content-backend.md).

Use `verify` as a deployment check. It exits with status 0 for a clean catalog
and status 1 after printing all detected checksum mismatches, missing applied
files and gaps in the migration sequence.

For a database with a custom SQL/JSON catalog, supply `--migrations-dir PATH`
before `status`, `migrate`, `rollback` or `verify`. Keep the catalog under the
database directory. Its numbered upgrades must form a continuous sequence
from the starting version, with one executable file per version. Register new
packaged Media SQL filenames in `DatabaseMigrator._MEDIA_CATALOG`. Downgrades
require a JSON migration defining `down_sql` for each version being removed.

`DatabaseMigrator` runs each migration body, its successful `schema_migrations`
entry, and its `schema_version` update in one `BEGIN IMMEDIATE` transaction.
A failure rolls back that migration's schema and data changes before recording
the failure. Earlier successful migration versions remain applied; a sequence
of versions is not one transaction. Backups remain available for recovery.

New SQL migrations should omit transaction controls. For compatibility, the
runner accepts one outer `BEGIN` / `COMMIT` (or `END`) pair in existing scripts
and owns that boundary itself. Shipped migration files stay unchanged so their
checksums continue to match previously recorded upgrades. Transaction controls
and foreign-key setting changes inside the body are rejected by SQLite's
authorizer, including statements containing comments. Trigger bodies and
semicolons in string literals remain valid.

Place `PRAGMA foreign_keys = OFF` / `ON` (or the equivalent `foreign_keys(OFF)` /
`foreign_keys(ON)` syntax) before and after the migration body, outside any
legacy wrapper. The runner executes these connection settings outside its
transaction. Other setting spellings in the body fail instead of being silently
ignored. These scripts are intended to run through `DatabaseMigrator`.

## SQLite AuthNZ version history

Each forward callback and its `schema_migrations` row commit together. Interrupted upgrades can resume after the last committed version. The SQLite writer rechecks the ledger before invoking a callback, including when two processes start against the same new file. The managed connection defers legacy callback commits, including an implicit commit made by Python's `executescript`. Direct calls to the historical callback functions retain their standalone commit behavior.

The registered table rebuilds that require foreign keys disabled declare this on the migration. The runner changes the connection setting before its transaction and restores the previous setting afterward. The standalone v82, v85 and v87 callbacks also manage this setting when called outside an active transaction. Use the registered runner for the v91 and v92 profile rebuilds.

The AuthNZ CLI takes the same migration lock for upgrades and rollbacks. It checks every recorded version above the requested rollback target before applying a down callback. A missing rollback or an unknown recorded version stops the operation with its schema and history intact. Supported rollbacks commit their callbacks and marker removals as one transaction. The intentionally retained billing tables have explicit no-op rollback callbacks.

An older build may already have committed part of a step without recording its version. The ledger cannot distinguish that state from a pending migration. Before resuming such a database, preserve a backup and compare the affected schema and data against the migration. Restore a known-good snapshot or perform a documented, verified repair when the data is ambiguous. The runner treats unrecorded versions as pending.

## SQLite permissions and failed-upgrade recovery

Migration snapshots live in `backups/` beside the source SQLite file. Each
snapshot has an exclusively reserved filename and an adjacent `.db.json`
sidecar that records its source path and version. Keep the pair together.
`DatabaseMigrator.rollback_to_backup(path)` verifies the recorded absolute
source path against the target before taking a safety snapshot and restoring.
This also supports older timestamp-named snapshots with a matching sidecar.

If the sidecar is missing, unreadable, or identifies a different source,
automatic restore fails. For an unverified historical file or a relocated
database, inspect a disposable copy offline and confirm its contents against
known records before using the deployment's recovery procedure. Historical
same-name collisions may already have overwritten an earlier snapshot.

Run upgrade preflight as the account that will perform migrations, after stopping
all server and worker writers. That account needs write access to each database,
its containing directory and any existing `-wal`, `-shm` or `-journal` files.
Readable data can pass an integrity check while these permissions still prevent
migration. Preflight reports the file or directory that needs attention; it does
not change permissions. Filesystem access can change after preflight, so a passing
check is not a guarantee that a later migration will complete.

If a permission failure interrupts startup, keep the original backup untouched.
With all users of the affected database stopped, correct ownership and access for
the migration account across the database, directory and existing SQLite sidecars,
then resume on the disposable upgrade target and compare the saved records.
Do not delete WAL files to clear the error: they can contain committed data.
Alternatively, restore the verified backup into a separate empty target, apply
the upgrade there and compare records before switching deployments. Do not run an
older binary on the migrated copy or merge a backup over a live data directory.

## Chat and Document Workspace catalog upgrade

The current ChaChaNotes versions are SQLite 92 and PostgreSQL 98. Two
lineages previously used SQLite 86 and PostgreSQL 92 for different catalogs.
The 86-to-87 and 92-to-93 steps handle either starting catalog and add
Research Study publication receipts. The following steps retain dev's
Persona video, conversation scope epoch, and unbound Workspace revision
changes in order. The final 91-to-92 and 97-to-98 steps reconcile databases
that already passed the original collision, including databases already
at dev's Workspace revision schema.

The upgrade retains existing Chat history and sequence values, startup and
provenance receipts, Document Workspace links, Study publications, and Persona
data. It does not infer insertion order for older messages.

Drain all server and worker processes using the database and retain a verified
pre-upgrade backup before starting the upgraded software. The older binaries
cannot reopen the new schema. A rollback requires restoring the pre-upgrade
backup into a separate target, not merely restarting an older binary or
changing the schema version marker.

On PostgreSQL, have the schema owner finish the migration before starting a
separate runtime role. Verify that Chat writers can insert into the message
insertion ledger and use its sequence, and that the runtime can read the ledger
and use the existing conversation lock. If Document Workspace is enabled,
verify its runtime needs on the link table with ordinary owner-scoped reads
and writes. Keep forced row-level security enabled. Do not grant migration
version writes or schema ownership to the runtime role. See the
[PostgreSQL setup guide](Development/POSTGRES_SETUP_GUIDE.md) for the owner and
runtime separation.

## SQLite Media search indexes

The first normal Media DB open after upgrading rebuilds the legacy media and
keyword FTS5 indexes from eligible source rows. The media index retains the
title and the exact body used for search, including the aliases configured
at indexing time. The keyword index retains the indexed spelling. SQLite
uses these stored values to remove obsolete terms during subsequent edits.

Allow space for the additional indexed text and time for a write transaction
on the first open of each database. Both indexes switch together. If repair
fails, a subsequent normal open retries it. Later opens keep the stored
indexes, including their existing synonym expansions.

## Legacy SQLite Media DB recovery

Automatic upgrades of existing file-backed Media DBs start at schema version
22. Versions 1–21 are rejected before invoking the packaged migrator, because
the package does not contain a supported earlier Media DB migration chain.
An empty database is initialized directly at the current version. This boundary
does not describe other logical databases or PostgreSQL migrations.

If startup reports an unsupported legacy version:

1. Stop the server and workers using that database. Preserve an untouched backup
   of the database and any SQLite `-wal` / `-shm` sidecars, plus the associated
   files and configuration. Work from a separate copy.
2. Use the previous server release that successfully opened this database to
   export the content it supports. If that release provides Chatbooks, see the
   [Chatbook guide](User_Guides/WebUI_Extension/Chatbook_User_Guide.md). Export
   coverage varies by release; inventory media, transcripts, notes, metadata,
   and source files before choosing a format. Keep the original backup even
   when export succeeds.
3. Start the current server with a separate, empty destination database/data
   directory. Import the supported export, or re-ingest preserved source files.
   Do not point the current server at the only copy of the legacy database.
4. Compare record counts and representative content, transcripts, relationships,
   and files with the original. Switch to the destination only after checking
   the data you need. Retain the old database for anything the export omitted.

This is a recovery procedure, not a guaranteed lossless automatic conversion.
If no compatible release can export the required data, preserve the backup and
seek a schema-specific migration before proceeding. Do not manually increase
`schema_version` to bypass the check or apply migrations for another database.

## Validated upgrade starting points

The 2026-10-23 X01 validation demonstrated upgrades from the published v0.1.32
package (Media schema23), and from genuine v0.1.43 and v0.1.46 source
installations. Each starting point covered SQLite/PostgreSQL content and Jobs
with single-user and multi-user authentication, old-data inventory, whole
configured backups, separate restores, owner-run migrations, ordinary runtime
access, new writes and saved-Chat reload. In v0.1.32 single-user mode, AuthNZ
remains SQLite even when content and Jobs use PostgreSQL; that is a hybrid
deployment, not PostgreSQL AuthNZ coverage. Prompts retain their SQLite sidecar.

v0.1.32 is the earliest tested published-package starting point. This does not
certify every intervening release or establish a lossless path for Media
schemas1–21. The v0.1.43/v0.1.46 results cover source deployments; their failed
published-wheel checks are not accepted by those source results.
Keep the separate backup and compare the complete configured deployment before
switching. See the [X01 acceptance record](Plans/IMPLEMENTATION_PLAN_uat_all_fixes_20261006.md#x01-supported-upgrade-selected-closure)
for exact coverage and recovery limits.

ADR assessment: no new support policy or migration architecture is introduced;
this records executed coverage within the existing migration boundary above.

## Migration lock ownership

File-backed Media and AuthNZ schema upgrades use a native file lock unless
Redis is configured. Keep the lock file in place. The operating system
releases the lock when the owning process exits. A configured Redis contender
waits for the Redis owner and fails on timeout. Local fallback is available
only when a caller explicitly allows it during Redis setup.

The Redis lease lasts five minutes and renews at one-third of that interval
while schema work runs. The runners confirm the owning token before each
version and before committing the recorded result. A failed renewal, expired
key, or replacement token rolls back the in-flight SQLite step and makes the
current run fail. Check the database's version and migration history before
retrying. Earlier committed versions remain; only databases interrupted on an
older build before managed callback transactions can contain partial writes
committed by a legacy migration callback without a recorded version.

## Temporary document upload handoffs

Short-lived document handoffs use
`<USER_DB_BASE_DIR>/document_upload_drafts.db`, shared by workers within that
configured deployment. This remains a SQLite store when content uses PostgreSQL.
Give separate deployments separate data roots.

After upgrading from the installation-wide draft store, recreate any pending
upload handoff by selecting its document again. The old
`Databases/document_upload_drafts.db` is neither read nor migrated automatically:
its numeric owner IDs cannot be safely attributed to a configured deployment.
Saved sources and Chats retain their normal migration and backup procedures.
