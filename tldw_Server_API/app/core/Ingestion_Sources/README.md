# Ingestion Sources

Ingestion_Sources manages persistent sync sources that feed Media DB or Notes from local directories, archives, and Git repositories. It owns source metadata, snapshots, diffing, artifact handling, sink application, local-directory entitlement checks, and Jobs-backed sync enqueueing while the worker and scheduler services run the actual background sync loop.

## Start Here

- `models.py` defines source types, sink types, policies, and shared dataclasses.
- `service.py` owns ingestion source CRUD, snapshots, artifacts, items, and events.
- `local_directory.py`, `archive_snapshot.py`, and `git_repository.py` build source snapshots.
- `diffing.py` compares snapshots and normalizes archive roots.
- `sinks/` applies sync changes to Media DB or Notes.
- `jobs.py` enqueues source sync jobs.
- Related API surface: `tldw_Server_API/app/api/v1/endpoints/ingestion_sources.py`.
- Related schemas: `tldw_Server_API/app/api/v1/schemas/ingestion_sources.py`.
- Related tests: `tldw_Server_API/tests/Ingestion_Sources/`.

## Responsibilities

- Create, list, update, and read ingestion source records.
- Keep source identity immutable after the first successful sync.
- Build source snapshots from allowed local roots, safe archive uploads, or Git repositories.
- Diff snapshots into created, changed, unchanged, and deleted items.
- Apply changes to Media DB or Notes through sink implementations.
- Persist source artifacts, sync items, snapshots, and events.
- Enqueue user-visible sync jobs in the Jobs system.
- Gate local-directory creation through feature flags and AuthNZ context.

## Module Map

- `models.py`: enums, dataclasses, and source identity structures.
- The SQLite AuthNZ pool creates source tables and upgrades legacy item presence in one transaction during initialization. On PostgreSQL, the AuthNZ owner bootstrap applies `tldw_Server_API/Databases/Postgres/Schema/postgresql_users.sql`. Deployments with a separate runtime role should apply this schema as the owner before starting the API or a standalone worker.
- `service.py`: source lifecycle, snapshot records, artifacts, items, and events.
- `local_directory.py`: filesystem snapshot builder with allowed-root and suffix checks.
- `archive_snapshot.py`: ZIP/TAR validation, extraction safety, artifact persistence, and retention.
- `document_metadata.py` projects PDF and EPUB parser results into raw metadata for local and archived files.
- `git_repository.py`: local and GitHub repository snapshot builder.
- `diffing.py`: snapshot comparison and archive root normalization.
- `jobs.py`: `ingestion_sources` sync job creation.
- `access_policy.py`: local-directory entitlement checks.
- `sinks/media_sink.py`: Media DB create, update, and canonical delete handling.
- `sinks/notes_sink.py`: Notes create, update, soft delete, and detached-conflict handling.

## How It Connects

- `ingestion_sources.py` exposes `/ingestion-sources` routes for CRUD, capabilities, directory browsing, archive upload, sync, items, and reattach flows.
- `app/services/ingestion_sources_worker.py` loads snapshots, diffs them, applies sinks, records degraded item state, and completes or fails Jobs.
- `app/services/ingestion_sources_scheduler.py` uses APScheduler to enqueue scheduled sync jobs.
- Media DB, ChaChaNotes DB, Storage, Jobs, AuthNZ, feature flags, and GitHub remote access are adjacent dependencies.
- API documentation lives in `Docs/API-related/Ingestion_Sources_API.md`.

## Architecture Notes

### Core Flow

- Source creation and archive staging happen in the API/service layer. Sync execution is asynchronous: `jobs.py` enqueues an `ingestion_sources` job, the worker claims it, loads the current snapshot, diffs against the previous successful snapshot, applies sink changes, then records source state and job completion.
- Local-directory, archive, and Git repository sources share the same diff and sink path after snapshot loading. Source-specific code should produce normalized relative paths and item metadata before reaching `diffing.py`.
- Archive sources stage a snapshot and artifact first; `_process_sync_job` either promotes those staged records to success or marks them failed with sanitized metadata.
- Scheduled syncs are APScheduler timers that enqueue Jobs work. They do not bypass the Jobs lifecycle or worker path.
- Set `INGESTION_SOURCES_WORKER_ENABLED=1` to run the sync consumer in the API process. It is opt-in, requires the `ingestion-sources` routes, and remains disabled when `TLDW_WORKERS_SIDECAR_MODE=1`. The lifecycle owns its stop event and retires it during job-poller quiescence; a queued acknowledgement alone does not mean the sync has completed.

### State And Data

- `service.py` reads and writes the tables for sources, snapshots, artifacts, source items, state, and events. `active_job_id`, `last_successful_snapshot_id`, and item sync status are the progress model.
- Archive uploads are stored under the ingestion-source artifact path and referenced from artifact rows; workers reload the persisted bytes rather than trusting request-local state.
- Source identity is intentionally immutable after the first successful sync so a source cannot silently point at a different root or repository.
- Remote GitHub scans still enumerate the full tree for deletion detection. Managed Notes bindings keep a verified Git blob ID, byte count and extraction policy in `git_blob`. Matching paths reuse their text hash. Changed, legacy, degraded and unreconciled paths fetch content, sharing a single attempt per blob within that scan. A matching text hash refreshes the binding without creating a note version. Bump `_GITHUB_EXTRACTION_POLICY` when changing how Git bytes decode to text.
- The worker reserves the source before scanning and excludes paths with unacknowledged Notes writes. If a hash-only entry still becomes a creation or update during publication, Notes rejects missing text and the worker marks the path degraded for retry. Missing or malformed tree identities always require a download. A successful note update replaces the binding, so changed text cannot inherit an earlier blob ID.

### Security And Operations

- Local directory creation is gated by feature flags and access policy. Directory browsing and snapshot building must continue to respect allowed roots and suffix filtering.
- Archive handling rejects traversal, symlink, encrypted ZIP, and unsafe member cases; keep extraction failures item-scoped where possible so syncs can degrade instead of losing all progress.
- GitHub access tokens are resolved inside the worker and passed only to Git snapshot helpers. Avoid persisting provider tokens in source metadata or artifacts.

### Scheduled sync cadence

Set `schedule_enabled` and supply a positive integer `schedule.interval_minutes` on creation or PATCH. Sources with no valid interval use `INGESTION_SOURCES_SCHEDULER_SCAN_SEC` (300 seconds by default, at least 30 seconds). The first enabled scan can run immediately. Later slots advance in UTC seconds from the previous scheduled slot. Missed intervals coalesce into one due job. Manual syncs keep their own Jobs identities and leave the scheduled cadence unchanged.

Scanners serialize against the source catalog before reserving a slot and its queue. Jobs owns admission, including exact replay after a lost response or a move to the archive. A queued or running scheduled job holds the next slot. A disable committed before reservation excludes the source. When a disable races an already reserved slot, the worker rechecks source state before claiming work and publishing. On upgrade, the scanner checks the owner's older permanent key across queues and anchors the cadence to its latest creation. Drain older scheduler processes before enabling upgraded replicas.

An unsubmitted reservation retries in its original queue for at least one day or one source interval, whichever is longer. Jobs keeps its receipt for another 30 days and permits later cleanup after the job is archived. After a longer outage the scanner coalesces an expired unsubmitted reservation into the latest due slot.

### Extension Checklist

- New source type: extend `models.py`, endpoint/schema validation, snapshot builder, worker dispatch, and source API/worker tests.
- New sink: add a `sinks/` implementation, update source creation validation, worker sink dispatch, and sink-specific tests.
- New sync status or event: update `service.py`, worker summaries, API response schemas if exposed, and item/state tests.

## Extension Points

- Add a source type by extending `models.py`, adding a snapshot builder, updating endpoint validation, and teaching the worker to dispatch it.
- Add a sink by creating a new implementation under `sinks/` and extending source creation validation.
- Change local-directory allowed roots in the config helpers used by `local_directory.py` and endpoint directory browsing.
- Add Git provider support in `git_repository.py` after matching its URL and size-safety checks.
- Extend sync event or item state in `service.py` and worker tests together.

## Testing

- Direct coverage lives under `tldw_Server_API/tests/Ingestion_Sources/`.
- Tests cover API flows, service schema behavior, workers, scheduler behavior, local directories, archive validation, Git repositories, sinks, path browsing, and local-directory access policy.

## Gotchas

- Git repository sources currently support the Notes sink only.
- Archive uploads reject traversal, symlink, encrypted ZIP, and unsupported member cases.
- Local-directory snapshots only include configured suffixes and skip symlinks.
- There is no module-specific job status endpoint; sync progress is surfaced through the shared Jobs path and ingestion source item state.

The worker executes content operations in the persisted job owner's non-admin authorization scope, restoring the prior context afterward. Missing or invalid persisted owners fail the acquired job without using payload identity as authority. Source lookup still requires the matching owner.
