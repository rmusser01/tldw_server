# Ingestion Sources API

Ingestion Sources provides a generic sync/import API for filesystem-backed content. A source can point at a local directory or a staged archive snapshot and sync into either the `media` sink or the `notes` sink.

The Sources workspace uses this API to manage sources, browse tracked paths, stage archive refreshes, and enqueue sync jobs.

See `Docs/Plans/2026-03-08-ingestion-source-sync-design.md` for the original design and tradeoffs.

## Endpoints

- `POST /api/v1/ingestion-sources` - create a source
- `GET /api/v1/ingestion-sources` - list sources
- `GET /api/v1/ingestion-sources/{source_id}` - get a source
- `PATCH /api/v1/ingestion-sources/{source_id}` - update mutable source settings
- `POST /api/v1/ingestion-sources/{source_id}/sync` - enqueue a manual sync
- `POST /api/v1/ingestion-sources/{source_id}/archive` - upload a new archive snapshot and enqueue sync
- `GET /api/v1/ingestion-sources/{source_id}/items` - inspect tracked source items
- `POST /api/v1/ingestion-sources/{source_id}/items/{item_id}/reattach` - reattach a detached notes item

## Core object: IngestionSource

Key fields:
- `id`, `user_id`
- `source_type`: `local_directory` or `archive_snapshot`
- `sink_type`: `media` or `notes`
- `policy`: `canonical` or `import_only`
- `enabled`
- `schedule_enabled`, `schedule_config`
- `config`
- `active_job_id`
- `last_successful_snapshot_id`
- `last_sync_started_at`, `last_sync_completed_at`, `last_sync_status`, `last_error`
- `last_successful_sync_summary`: summary of the last successful run, including counters like `processed`, `degraded_items`, `sink_failed_items`, `ingestion_failed_items`, `detached_conflicts`
- `created_at`, `updated_at`

## Source types

### `local_directory`

`config` requires:

```json
{
  "path": "/absolute/path/under/an/allowed/root"
}
```

Notes:
- Paths must resolve under `INGESTION_SOURCE_ALLOWED_ROOTS`.
- V1 supports manual sync and optional scheduled rescans.
- Local directory sources are intended for self-hosted/admin-controlled deployments where workers can access the configured path.

### `archive_snapshot`

`config` is currently empty on create:

```json
{}
```

Refreshes are driven by `POST /api/v1/ingestion-sources/{source_id}/archive`.

Supported archive upload formats:
- `.zip`
- `.tar`
- `.tar.gz`, `.tgz`
- `.tar.bz2`, `.tbz2`
- `.tar.xz`, `.txz`

Safety rules:
- path traversal members are rejected
- symlinks are rejected
- encrypted ZIPs are rejected

## Sink types

### `media`

Use for broader document ingestion. Mixed sources can include Markdown, text, HTML, JSON, XML, DOCX, RTF, PDF, and EPUB. Each source and relative path identifies a separate Media record, even when two files have identical text. A change to a file normally creates a new version on its existing record.

Older catalogs may have several files bound to one record. A changed file gets a separate record on its next sync. Removing a file under `canonical` releases its shared binding and keeps the record for the other files. Missing `import_only` files retain their bindings and still count as references. If a file needs a new record but its source URL is still occupied, the worker reports a retryable sink error and leaves the existing record untouched. This also applies when a previously detached file returns or the record is still in the trash.

### `notes`

Use for text-first note sync. Notes are latest-state sync in v1 and do not preserve full historical note bodies by themselves.

If a sync-managed note is edited locally and diverges, the item becomes `conflict_detached` instead of being overwritten on the next sync.

## Create

`POST /api/v1/ingestion-sources`

Example request for a local-directory notes source:

```json
{
  "source_type": "local_directory",
  "sink_type": "notes",
  "policy": "canonical",
  "enabled": true,
  "schedule_enabled": false,
  "schedule": {},
  "config": {
    "path": "/srv/tldw/notes"
  }
}
```

Example response:

```json
{
  "id": 12,
  "user_id": 1,
  "source_type": "local_directory",
  "sink_type": "notes",
  "policy": "canonical",
  "enabled": true,
  "schedule_enabled": false,
  "schedule_config": {},
  "config": {
    "path": "/srv/tldw/notes"
  },
  "active_job_id": null,
  "last_successful_snapshot_id": null,
  "last_sync_started_at": null,
  "last_sync_completed_at": null,
  "last_sync_status": null,
  "last_error": null,
  "last_successful_sync_summary": {},
  "created_at": "2026-03-08 12:00:00",
  "updated_at": "2026-03-08 12:00:00"
}
```

## List

`GET /api/v1/ingestion-sources`

The shared WebUI and extension request one owner-scoped page at a time. Start with
`?paged=true` (50 rows) or `?limit=25` (1–200 rows). Sources are ordered by ascending
ID. A paged response has the shape `{"sources": [...], "next_cursor": 12}`. Pass the
returned cursor and the same limit to the next request, such as
`?limit=25&cursor=12`. Stop when `next_cursor` is null. A cursor alone starts a
50-row page immediately after that key. Subsequent requests see current catalog
state, so new keys before a cursor require a fresh traversal.

During the v1 transition, omitting `paged`, `limit`, and `cursor` returns the
complete JSON array in its original order. The server streams large legacy arrays
in bounded database batches. Clients migrating from arrays should first support
the page envelope, then opt in and follow cursors. Older servers ignore the page
parameters and return their complete array.

Example response:

```json
[
  {
    "id": 12,
    "user_id": 1,
    "source_type": "archive_snapshot",
    "sink_type": "media",
    "policy": "canonical",
    "enabled": true,
    "schedule_enabled": false,
    "schedule_config": {},
    "config": {},
    "active_job_id": null,
    "last_successful_snapshot_id": 44,
    "last_sync_started_at": "2026-03-08 12:05:00",
    "last_sync_completed_at": "2026-03-08 12:05:03",
    "last_sync_status": "success",
    "last_error": null,
    "last_successful_sync_summary": {
      "processed": 8,
      "created": 2,
      "changed": 1,
      "deleted": 0,
      "unchanged": 5,
      "degraded_items": 1,
      "sink_failed_items": 1,
      "ingestion_failed_items": 0,
      "detached_conflicts": 0,
      "current_item_count": 8
    }
  }
]
```

## Get

`GET /api/v1/ingestion-sources/{source_id}`

Returns the same object shape as list, including `last_successful_sync_summary`.

## Update

`PATCH /api/v1/ingestion-sources/{source_id}`

Mutable fields:
- `policy`
- `enabled`
- `schedule_enabled`
- `schedule`

Example request:

```json
{
  "policy": "import_only",
  "schedule_enabled": true,
  "schedule": {
    "cron": "0 * * * *",
    "timezone": "UTC"
  }
}
```

Important constraints:
- `source_type`, `sink_type`, and source identity are immutable after the first successful sync.
- Attempts to change immutable fields after first success return `409`.

## Manual sync

`POST /api/v1/ingestion-sources/{source_id}/sync`

Response:

```json
{
  "status": "queued",
  "source_id": 12,
  "job_id": 301
}
```

Both manual sync and archive upload return HTTP 409 for a disabled source and
HTTP 404 for an unknown or unowned source. Re-enable the source with
`PATCH {"enabled": true}` before retrying. HTTP 202 means Jobs accepted the work.
Manual sync checks source status on a non-blocking owner read before enqueueing
for Jobs; a disable after that decision is enforced by the worker under the
source lock before claiming work and before sink publication.

## Archive refresh

`POST /api/v1/ingestion-sources/{source_id}/archive`

Multipart form field:
- `archive`: ZIP or tar-family upload

Response:

```json
{
  "status": "queued",
  "source_id": 12,
  "job_id": 302,
  "snapshot_status": "staged"
}
```

The upload returns HTTP 202. Each accepted archive has its own staged snapshot
and queue request. An upload disabled during transfer receives HTTP 409 before
its snapshot or artifact is committed. If the source is disabled after
acceptance, the worker checks again before extracting and before writing to the
sink, failing the job with a disabled-source message while leaving the staged
snapshot and last successful snapshot intact. When the queue acknowledgement is
unavailable, both `status` and `snapshot_status` are `pending_enqueue` and
`job_id` is null. The ingestion worker retries the handoff using the same
request key. A completed job reports its `snapshot_id`. If a newer snapshot has
already published, the older job reports `superseded` and leaves the newer
contents in place. Manual sync handles staged uploads from earlier server
versions.

If Jobs cancels an upload before it publishes, cleanup records the cancellation
and removes its raw file after the failed-upload retention interval. Unconfirmed
or active Jobs keep their files. A recorded publication remains available for replay.

Long-running syncs renew their Jobs lease. If a worker stops after changing a
note or media item, the next delivery repairs its source binding before applying
the current diff. A retry after a committed snapshot returns the recorded job
result. Cancellation stops new item writes. An item whose write had already
started can become visible before the catalog records its binding.

The server limits each archive to 10,000 entries, 50 MiB per regular member
and 250 MiB total expanded member bytes by default. Configure these limits with
`INGESTION_SOURCES_ARCHIVE_MAX_MEMBERS`, `INGESTION_SOURCES_ARCHIVE_MEMBER_MAX_BYTES`
and `INGESTION_SOURCES_ARCHIVE_TOTAL_MAX_BYTES`. Unsupported file formats count
toward the limits. Their contents are skipped for extraction. TAR readers still
advance through the underlying stream. A rejected refresh preserves the last
successful snapshot and its bindings.

## Items

`GET /api/v1/ingestion-sources/{source_id}/items`

Use the same page controls as the source list. Item pages have the shape
`{"items": [...], "next_cursor": "docs/a #1.md"}` and are ordered by
`normalized_relative_path`. Pass the returned path verbatim through your query
encoder (for example `?limit=25&cursor=docs%2Fa%20%231.md`). Keep filters and
page size consistent across requests. Omit `present_in_source` to browse all
retained history, use `true` for current paths or `false` for absent paths.
`sync_status` accepts an exact status or `degraded` for ingestion and sink
errors. Filters apply before the page limit. Existing unpaged requests receive
the complete array, including historical items.

Example response:

```json
[
  {
    "id": 77,
    "source_id": 12,
    "normalized_relative_path": "alpha.md",
    "content_hash": "b1946ac92492d2347c6235b4d2611184",
    "sync_status": "sync_managed",
    "binding": {
      "note_id": "note-123",
      "sync_status": "sync_managed",
      "current_version": 4
    },
    "present_in_source": true
  }
]
```

Common `sync_status` values:
- `sync_managed`
- `active`
- `conflict_detached`
- `degraded_ingestion_error`
- `degraded_sink_error`
- `archived`

## Reattach

`POST /api/v1/ingestion-sources/{source_id}/items/{item_id}/reattach`

This is only supported for `notes` sinks and only when the item is currently `conflict_detached`.

It restores the binding to `sync_managed` and clears the tracked content hash so the next sync reapplies upstream content.

## Failure model

Sync runs are source-scoped, but failures are isolated per item where possible:
- extraction/parsing failure marks an item `degraded_ingestion_error`
- sink apply failure marks an item `degraded_sink_error`
- notes divergence marks an item `conflict_detached`

Successful items in the same run still apply, and the last successful snapshot summary records the degraded counters.

## Current limitations

- Archive refresh is snapshot-based; archive item rename continuity is still `delete + create`.
- Notes sync is latest-state sync, not full note-history preservation.
- The public API currently exposes source and item state, but not a dedicated job-status endpoint for ingestion sources beyond the shared Jobs system.
