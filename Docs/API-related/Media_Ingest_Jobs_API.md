# Media Ingest Jobs API

Submit background media ingestion jobs with cancellation support.

Base path: `/api/v1/media`

## Importing a collection of papers

`POST /api/v1/paper-search/ingest/batch` accepts 1–25 papers and returns an outcome for each item in order. Select one source per item with `doi`, `pmcid`, `arxiv_id` or `pdf_url`. A direct PDF may also carry its DOI as provenance. An invalid batch returns HTTP 422 before provider work begins.

| Setting | Range | Default |
| --- | --- | --- |
| `chunk_size` | 50–4,000 | 500 |
| `chunk_overlap` | 0–1,000 and below the chunk size when chunking is enabled | 200 |
| `ocr_dpi` | 72–600 | 300 |
| `ocr_min_page_text_chars` | 0–2,000 | 40 |

Direct and provider-resolved PDF downloads through the paper HTTP client accept up to 50 MiB per file. A smaller positive `[Media-Processing] max_pdf_file_size_mb` lowers the limit. The response must start with the PDF signature even when the server supplies a generic content type. PMC OA uses its own downloader.

For a larger import, resolve provider IDs to PDF URLs or files first. Submit them to `POST /api/v1/media/ingest/jobs` as media form data. Keep the returned batch ID and each accepted job ID alongside the original paper identifiers. After an interruption, query `GET /api/v1/media/ingest/jobs?batch_id=...` and check individual results before retrying missing items. Use stable per-item keys for collection URL submissions as described below. The synchronous endpoint never enqueues rejected batches.

## Related Connector Sync Jobs

External file-hosting sync does not use the `/api/v1/media/ingest/jobs` endpoints directly.
Google Drive and Microsoft OneDrive source sync runs are queued through the connectors API and the core Jobs domain `connectors`.

- Connector endpoints:
  - `POST /api/v1/connectors/sources/{source_id}/import` - queue an import
  - `GET /api/v1/connectors/sources/{source_id}/sync` - source-level sync status, cursor state, webhook status, and active job summary
  - `POST /api/v1/connectors/sources/{source_id}/sync` - queue a manual `incremental_sync` job
  - `POST /api/v1/connectors/providers/{provider}/webhook` - webhook callback that validates, dedupes, and queues `incremental_sync`
- Connector job types currently used for file-hosting sync:
  - `import` - source creation / legacy bootstrap path
  - `incremental_sync` - cursor-backed delta sync
  - `subscription_renewal` - webhook renewal before expiry
  - `repair_rescan` - scheduled replay/full-rescan recovery when a source is marked `needs_full_rescan`
- Sync job result payloads include `processed`, `skipped`, `failed`, and, for file-hosting sync, `degraded` counts.

When a role has a positive `max_jobs_per_day`, manual imports and syncs share the owner's limit across all connector sources and job types. Jobs counts new connector jobs by UTC creation day. At the limit, a new request returns HTTP 429. Reusing an active source job or retrying the same source and job type with the original `X-Request-ID` returns the existing job without consuming another slot.

Checkpoint writes preserve webhook state and the active job reservation. Subscription renewals preserve the cursor. Omitting a field keeps its current value, while an explicit null clears a nullable field.

### Google Drive watch renewal

The worker keeps the current notification channel active while registering a replacement. It validates the new channel and expiry, then saves the replacement and the pending stop together before asking Drive to stop the previous channel. If registration fails, the current channel remains usable until its own expiry.

Only the saved channel routes notifications. The callback still checks the channel token and deduplicates delivery receipts. The connector scheduler requests an incremental sync after the switch to cover notifications that arrived during renewal. It also retries unfinished stops without creating another replacement. A stop that reports the channel already absent counts as successful.

Keep the connector scheduler and worker running for automatic recovery. If the worker exits between remote registration and saving the replacement, the unrecorded channel may remain at Drive until it expires. Its notifications cannot select the source.

## Resuming a Quick Ingest collection

The WebUI keeps its plan key with the draft and uses a stable source key for each queue row. The authenticated account owns the plan. A fresh draft may import the same URL into a separate collection.

| Request | Effect |
| --- | --- |
| `PUT /api/v1/media/collections/quick-ingest-plans/{plan_key}` | Atomically create or resume the collection and the requested rows. The body contains `collection` and an `items` array of `{source_key, item}`. The response contains `collection_id` and the current row and `dispatch_state` for each requested key. |
| `GET /api/v1/media/collections/quick-ingest-plans/{plan_key}/sources/{source_key}` | Read a source receipt. An unknown source returns HTTP 404. This operation creates no collection rows or jobs. |
| `POST /api/v1/media/collections/quick-ingest-plans/{plan_key}/sources/{source_key}/claim` | Reserve the initial source or an explicit retry of a confirmed terminal failure. A reservation can survive the browser closing before it sends the work. |
| `POST /api/v1/media/collections/quick-ingest-plans/{plan_key}/sources/{source_key}/dispatch/{transport}` | Submit the source using `jobs`, `web`, or `add` and the source attempt's `retry_count` and `idempotency_key` query parameters. The receiver records the canonical job or Media ID before acknowledging a successful dispatch. |

If the setup response is lost, repeat the `PUT` with the same keys. A completed source returns its saved Media ID. An accepted job returns its existing job ID. Replaying setup preserves edited metadata and source order. After a dispatch with an uncertain outcome, read the source receipt before taking further action. A Jobs admission rejection with HTTP 429 and the code `plan_jobs_quota_rejected` changes the source to `fallback_ready`. Only then can the client use the planned `add` fallback. A native file rejected during upload validation has a failed receipt. The user can correct it and request a new attempt on the same source. A confirmed analysis-quota refusal before processing also leaves that source eligible for an explicit retry.

When a web crawl ends in failure before saving any article, the planned web endpoint returns the crawler’s HTTP error and records a failed source receipt. If the crawler confirms cancellation before the Media save begins, the receipt records the source as cancelled. Both outcomes allow an explicit retry in the same collection and source row. When policy refuses an article summary before storage, the planned web endpoint returns the original HTTP 400. The source receipt retains up to 1,000 characters of the refusal detail. Reading that receipt does not request another summary. After a disconnect during a save, read the receipt. A source that still shows processing has an unconfirmed outcome, and the server blocks another write for that attempt.

## OneDrive browse pagination

Call `GET /api/v1/connectors/providers/onedrive/sources/browse` with
`account_id` and optionally `parent_remote_id`. Pass the returned
`next_cursor` unchanged as `cursor` for the same account and folder.
The signed position expires after 15 minutes. Treat it as private.
It remains valid through an access-token refresh.

Restart from the first page after HTTP 400 (`Invalid OneDrive cursor`).
This includes old raw URLs, an expired position, a changed account or
folder, and positions issued before a connector secret rotation. Pagination
requires the same `CONNECTOR_ONEDRIVE_CLIENT_SECRET` on all workers. An
unavailable signing configuration returns HTTP 503 when a cursor is needed.

Background sync keeps the source's existing Graph delta checkpoint. It
does not use browse cursors. Both paths check the HTTPS Graph origin and
resource before following a continuation and do not follow redirects.
An invalid link in a browse response produces HTTP 502.

## Endpoints

- POST `/ingest/jobs` - Submit jobs (one job per item)
  - Body: multipart form-data matching `/media/add` fields plus optional `files`
  - Response: `{ batch_id, jobs: [{ id, uuid, source, source_kind, status }], errors: [] }`
  - Retrying a full set of collection URL jobs returns the original job IDs and cancellation batch for that owner. Submit new sources separately. A known mismatch returns HTTP 409 before job creation. If two requests race after one has accepted a source, `errors` identifies the affected source and `jobs` lists the jobs accepted into the returned batch.
  - New uploads with idempotency keys and new collection-bound URL retries use the primary media worker queue. A retry can recover an existing job from its original queue when heavy-worker availability changes.
  - Notes: `errors` contains per-item staging failures; if every item fails, response uses HTTP 207.

- GET `/ingest/jobs?batch_id=...` - List jobs for a batch (owner or admin)
  - Response: `{ batch_id, jobs: [MediaIngestJobStatus...] }`
  - Notes: Uses indexed `batch_group` lookup with legacy payload fallback for older rows.

- GET `/ingest/jobs/{job_id}` - Get job status (owner or admin)
  - Response includes progress fields (`progress_percent`, `progress_message`), result summary,
    and payload metadata (`media_type`, `source`, `source_kind`, `batch_id`).
  - A job that asks for analysis while its owner is over an LLM quota still stores the item, without
    analysis. Its `result` has `status: "Warning"`, the warning
    `Analysis skipped: LLM quota exceeded (<category>).` and
    `analysis_error: {"code": "llm_quota_exceeded", "message": ...}`.

- DELETE `/ingest/jobs/{job_id}` - Cancel a job (owner or admin)
  - Response: `{ success, job_id, status, message }`

- POST `/ingest/jobs/cancel?batch_id=...` - Cancel jobs for an entire batch (owner or admin)
  - Alias: `session_id` can be provided instead of `batch_id`
  - Optional query: `reason`
  - Response:
    - `{ success, batch_id, requested, cancelled, already_terminal, failed, message }`

- GET `/ingest/jobs/events/stream` - Stream ingest job events via SSE (owner or admin)
  - Optional query: `batch_id` to scope to one batch
  - Optional query: `after_id` to resume from a previous event id
  - Stream events:
    - `snapshot` event containing current job statuses
    - `job` events containing incremental `event_id`, `job_id`, `event_type`, and `attrs`

## Ingestion outcomes

A completed single-item ingestion job returns a saved `result.media_id`. A duplicate returns the existing media ID and resolves its collection item as `skipped_existing`. Optional analysis warnings can accompany a saved media ID. An email archive that saves only its children returns their ordered `child_db_results` and a null parent `media_id`. Its collection item completes without a parent link.

When conversion fails or returns no saved item, the job records a failure. A temporary processor or storage failure can return the job to the queue while retries remain. Its collection item stays in progress during those retries. On terminal failure the collection records the sanitized error. Replaying an already saved input uses the normal ingestion duplicate policy, including the submitted overwrite setting.

## Cancellation Semantics

- Cancellation is cooperative and best-effort.
- Queued jobs are cancelled immediately.
- In-flight jobs check cancellation before persistence and finalize as `cancelled` without DB writes.
- Audio/video ingestion attempts to preempt long-running FFmpeg/STT work when cancellation is requested.
- Batch/session cancellation applies the same semantics to each matched non-terminal job.

## Worker

- Service: `tldw_Server_API/app/services/media_ingest_jobs_worker.py`
- Env flags:
  - `MEDIA_INGEST_JOBS_WORKER_ENABLED`: `true|false` (default follows the `media` route policy; set `false` to disable the in-process worker)
  - `MEDIA_INGEST_JOBS_QUEUE`: queue name (default `default`)
  - Set the same Jobs configuration on the API and worker. A PostgreSQL DSN in `JOBS_DB_URL` takes precedence over `JOBS_DB_PATH`.
  - For SQLite, use `JOBS_DB_PATH` to select the file (default `Databases/jobs.db` under the project root). The filename in a SQLite URL is ignored. The shared API dependency warns on an unsupported URL scheme and falls back to the configured SQLite path or default.

## Staging

- The API stages each file separately and removes the temporary directory for any rejected upload. If a later file hits the per-user job limit, the API returns HTTP 429 and workers can still process the files already accepted.
- If admission ends without an acknowledgement, the API checks the server-issued job UUID for that owner. A matching job keeps the file. If Jobs confirms there is no row, the API removes the directory. If Jobs cannot confirm ownership, the API retains the directory, logs the job UUID and reports an unconfirmed upload. An operator may need to remove the directory after verifying that no job uses it.
- The worker retains the staged upload across automatic retries and releases it after acknowledged completion, terminal failure, or cancellation.
