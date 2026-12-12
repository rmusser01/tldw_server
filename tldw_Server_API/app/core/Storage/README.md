# Storage

Storage defines shared storage abstractions and local filesystem helpers used by generated files, user files, media-adjacent artifacts, TTS outputs, voice uploads, and quota checks. The package provides the common backend interface, a local filesystem backend with sanitization/validation helpers, generated-file registration helpers, and quota enforcement against AuthNZ storage policy.

## Start Here

- `storage_interface.py` defines the async `StorageBackend` protocol and storage exceptions.
- `filesystem_storage.py` implements local filesystem persistence with path sanitization and streaming reads.
- `generated_file_helpers.py` coordinates generated-file storage and database registration.
- `quota_enforcement.py` checks user/org/team storage quotas before writes.
- Related API surface: `app/api/v1/endpoints/storage*.py` and `app/api/v1/endpoints/admin/admin_storage_quotas.py`.
- Related tests: `tests/Storage/`.

## Responsibilities

- Provide a common async storage backend interface for storing, retrieving, streaming, deleting, and sizing stored objects.
- Store filesystem-backed objects under user/media-scoped paths using the backend's path component sanitization and validation helpers.
- Register generated files and their metadata with the database layer after bytes are written.
- Enforce AuthNZ-backed hard and soft storage quota checks before accepting new data.
- Support cleanup flows used by file artifacts, image generation, voice/TTS storage, and VN assets.

## Module Map

- `storage_interface.py` - backend protocol and `StorageError`.
- `filesystem_storage.py` - local backend implementation and path construction/validation helpers.
- `generated_file_helpers.py` - generated-file write and metadata registration helpers.
- `quota_enforcement.py` - storage quota lookup and enforcement.
- `backup_schedule_jobs.py` - compatibility shim for admin backup schedule helpers now owned by `app/core/Admin_Backups/`.

## How It Connects

- Storage endpoint modules in `app/api/v1/endpoints/storage.py`, `storage_user_files.py`, `storage_user_folders.py`, `storage_download.py`, `storage_usage.py`, and `storage_trash.py` expose user-facing storage operations.
- `app/api/v1/utils/storage_helpers.py` contains shared conversion and authorization helpers used by storage endpoints.
- `app/api/v1/endpoints/storage_admin_quotas.py` and `app/api/v1/endpoints/admin/admin_storage_quotas.py` expose storage quota administration.
- AuthNZ quota repositories provide quota state used by `quota_enforcement.py`.
- `app/core/File_Artifacts/`, `app/core/Image_Generation/`, `app/core/TTS/`, `app/core/VoiceAssistant/`, and `app/core/VN_Assets/` use storage helpers for file persistence and cleanup.

## Architecture Notes

### Core Flow

- Callers obtain the configured backend through `get_storage_backend()` and use
  the async `StorageBackend` protocol instead of constructing paths directly.
- `FileSystemStorage` sanitizes path components, resolves paths under the
  configured root, writes bytes, and streams reads back to endpoint helpers.
  Keys must be relative and cannot contain parent references or symlink
  components, even when a link points to another file inside the root.
  Invalid keys return false from `exists` and raise `StorageError` elsewhere.
- Ingestion computes SHA-256 as the backend reads each original. The filesystem
  backend copies and hashes bounded chunks off the event loop. A backend that
  inspects a header can rewind before copying the complete stream.
- Retained media originals use a fresh storage key for each upload. The new
  registration and retirement of earlier originals commit together. A cleanup
  failure leaves the superseded registration available for a later cleanup.
  New requests select the latest original. An in-flight download keeps its
  opened reader until the response finishes or the client disconnects. If a
  filesystem rename finishes during cancellation, `PublishedFileCancelled.path`
  identifies the newly written key so ingestion can remove its unregistered bytes.
- Backends may implement `retrieve_range(path, start, length)` for byte ranges.
  The filesystem backend seeks once and reads only the requested extent.
  Existing backends can continue to supply their sequential stream.
- Generated outputs use `generated_file_helpers.py` to write bytes and then
  register metadata in the AuthNZ generated-files repository; both sides are
  part of the same logical operation.
- Before accepting quota-bound writes, endpoints and feature modules should call
  `check_storage_quota()` with the user/org/team context and projected byte
  delta.

### Retained upload quotas

For PDF, document and ebook uploads with `keep_original_file`, ingestion
checks storage per saved item. A quota refusal keeps the processed media,
sets `original_file_stored` to false and adds the warning
`Original file not stored: storage quota exceeded`. Other items continue.
Replacing an original frees the previous active version's allowance.

The API copies each file to a unique private key before taking the AuthNZ
user lock. It measures the stored bytes, checks the current owner allowance,
and registers the file in Media while holding that lock. Rejection or a
failed registration removes the unregistered copy. A cleanup failure can
leave an orphan for storage maintenance.

AuthNZ startup adds `users.retained_media_bytes`. The field tracks the
part of `storage_used_mb` already charged for originals. Run the owner
migration before starting restricted PostgreSQL processes. Directory
recalculation preserves this component, including when `FILE_STORAGE_PATH`
points at the user-data root. Each admission reconciles active MediaFiles,
including files registered before upgrade and any Media commit that
survived an interrupted AuthNZ transaction. For immediate repair with a
user-scoped Media database, call
`await service.reconcile_media_originals(user_id, media_db)`.

### Persistent Root And Upgrades

The factory defaults to `DatabasePaths.get_user_db_base_dir() / "user_files"`,
under the configured `USER_DB_BASE_DIR`. Set that database root to persistent
storage outside a replaceable installation. `FILE_STORAGE_PATH` takes precedence
over an explicit `settings.file_storage_path`; otherwise the profile default is
used. Backend reuse follows the resolved root, so a profile change cannot retain
the first profile's backend. Relative keys remain `<owner>/media/<id>/<filename>`.

Older versions defaulted to `<installation>/Databases/user_files`. Before replacing
that installation, stop its writers and back up both its MediaFiles metadata and
blob tree. Confirm which deployment owns that tree: independent profiles may have
reused numeric IDs there. For an unambiguously owned tree, either set
`FILE_STORAGE_PATH` to its preserved absolute root, or copy the complete verified
tree to the new profile's `user_files` root without changing relative keys. Verify
file counts, hashes and authenticated downloads before retiring the old copy.
If ownership is mixed or uncertain, keep the source intact and reconcile against
each profile's file records first. There is no automatic legacy-root fallback,
copy or deletion. A path change cannot recover an already-missing blob.

The optional original-file cleanup service uses the same filesystem root as the
writer. It checks each owner's existing SQLite database or the shared PostgreSQL
Media owner inventory, including soft-deleted registrations. Call
`cleanup_orphaned_files(dry_run=True)` to count eligible files. A normal run
checks references and file identity again before unlinking an old original.
Empty directories stay in place. The result reports the number selected and
removed, bytes reclaimed and skipped owner scopes. A degraded run can still
reclaim files for verified owners. Owner discovery failures preserve the entire
tree. Directory traversal requires descriptor-relative filesystem access with
no-follow support. On platforms without it the service reports degraded and
preserves the files. The periodic scheduler remains opt-in.

### Permanent deletion

An ordinary soft deletion leaves bytes available for restore. A permanent deletion
first commits the file to trash with the internal `purge_pending` policy. This
releases active usage once and blocks restore and retention edits. The service
then removes bytes under the owner's storage root unless another registration
still references them. After the row is removed, it updates TTS history.

Retry a failed purge with the same IDs. A retry tolerates missing bytes and skips
completed bulk items. The trash cleanup job also retries old entries. Each item
commits independently, so a failed batch may have completed earlier items.

### State And Operations

- Filesystem storage state and generated-file DB metadata can drift if callers
  bypass helpers or fail after one side of the operation. Cleanup code should
  account for orphaned files and orphaned metadata.
- Quota checks distinguish hard-limit denial from soft-limit warnings. Do not
  turn soft-limit warnings into hard failures without updating admin quota tests.

### Extension Checklist

- New backend: implement `StorageBackend`, add path/stream/delete/size tests,
  and keep `get_storage_backend()` reset behavior testable.
- New generated artifact type: add a `save_and_register_*` helper or extend an
  existing one, register metadata consistently, and add cleanup/orphan tests.
- Quota policy change: update `quota_enforcement.py`, storage admin endpoints,
  and `tests/Billing/test_storage_quota_guard.py` or `tests/Storage/`.

## Extension Points

- For a new storage backend, implement `StorageBackend` in `storage_interface.py` and add backend-specific tests.
- For new generated-file metadata, inspect `generated_file_helpers.py` and the relevant DB registration path first.
- For quota policy changes, update `quota_enforcement.py` and admin quota endpoint tests together.
- For cleanup behavior, add tests under `tests/Storage/` or the consuming module's cleanup tests.

## Testing

- `tests/Storage/`
- `tests/Files/`
- `tests/Admin/test_admin_storage_quotas.py`
- `tests/Image_Generation/test_reference_images.py`
- `tests/VN_Assets/test_storage_cleanup.py`

## Gotchas

- Path handling is implemented by component sanitization and a resolved-path prefix check; callers should use the storage backend/helpers instead of assembling stored paths manually.
- Quota enforcement intentionally blocks hard-limit and remaining-space violations, but logs and allows soft-limit cases.
- Generated-file helpers usually need to write bytes and register database metadata; doing only one side leaves orphaned state.

## Generated-file accounting

Treat preflight checks as advisory. During registration, the service locks the user and applicable shared quota owners, rechecks enabled limits, and commits the file record and usage changes in one AuthNZ transaction. Each shared pool's admission decision and reported status use the same snapshot. Disabling enforcement still records usage.

The caller owns any staged bytes. If registration fails, the database rolls back the record and counters, and the caller must remove the staged file before retrying. See `save_and_register_image` for an example.

Bulk soft deletion deduplicates selected IDs and reads records in batches before and after locking the quota owners. It debits only records returned by the conditional update, so retries leave previously deleted files out of the totals.
