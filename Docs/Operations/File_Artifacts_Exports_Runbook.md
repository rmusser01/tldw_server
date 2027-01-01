# File Artifacts Exports Runbook

## Scope
Operational guidance for async file artifact exports created via `POST /api/v1/files/create`
when `export.async_mode` is `async` or `auto`.

## Table validation

The API checks the requested export format before saving the artifact or submitting a job. JSON table exports require unique column names after conversion to strings. Duplicate names return HTTP 422 with `duplicate_columns`. CSV and XLSX retain repeated headers in their original positions and return a warning.

XLSX cells accept strings, finite numbers within the workbook range, booleans and null. JSON exports can also retain nested arrays and objects. An invalid worksheet title, an unsupported cell value or a character that workbook XML cannot store returns HTTP 422 with the field path in `detail.errors`.

## XLSX export memory and temporary storage

The XLSX writer streams each sheet to a temporary XML file, then packages those files into the returned XLSX bytes. Allow space in the worker's temporary directory for all sheets in uncompressed form. Each sheet closes before the next opens. An interrupted write or save discards this workbook's temporary files. The source rows and final ZIP still occupy memory.

In a local comparison on Python 3.14.3 with openpyxl 3.1.5, peak Python allocations during export fell from **50.93 MiB to 1.12 MiB** (97.8%). Each run warmed up the writer and started `tracemalloc` after constructing the same two sheets of 5,000 rows and 20 columns each, with headers `col0` through `col19` and consecutive integers 0 through 199,999. Both byte results reopened in read-only mode with identical sheet order, headers and values. This measures writer allocations for that input and excludes source construction and native library memory.

## Worker Modes
- In-process: set `FILES_JOBS_WORKER_ENABLED=true` on the API server.
- External: run `python -m tldw_Server_API.app.core.File_Artifacts.jobs_worker`.
- If no worker is running, exports stay in `pending` until a worker starts.

## Required Configuration
- `JOBS_DB_URL` (optional): set for Postgres-backed Jobs.
- `FILES_JOBS_QUEUE` (optional, default `default`): ensure API + worker match.
- `FILES_JOBS_LEASE_SECONDS` (optional): job lease duration.
- `FILES_INLINE_MAX_BYTES` or config.txt `[Files] inline_max_bytes` (optional): inline export size cap (default 256KB).

### Generated image limits

In `[Image-Generation]`, `acquisition_max_bytes` defaults to 16 MiB (16777216 bytes). This limit applies independently to each provider JSON response, downloaded or local image, decoded payload and converted file. Allow room for base64 and JSON overhead when configuring providers that return embedded images. Raster dimensions must fit `max_pixels` and the shared 16777216-pixel ceiling.

Generated PNGs must end with a complete IEND chunk and its valid checksum. A CMYK JPEG can be returned unchanged for JPEG output or converted to RGB for PNG output.

The separate `inline_max_bytes` setting defaults to 4000000 bytes for images. Durable workflow files may exceed this threshold. The public image export endpoint still requires inline delivery. Raising its threshold alone cannot increase the acquisition limit.

## Verification
1. Submit an async export:
   - `POST /api/v1/files/create` with `export.async_mode=async`.
2. Poll status:
   - `GET /api/v1/files/{file_id}` returns `export.status=pending` then `ready`.
3. Download:
   - `GET /api/v1/files/{file_id}/export?format=...` serves the file once. A repeat for the consumed generation returns HTTP 409 with `export_consumed`. An expired export returns 404.
4. Inspect Jobs (admin):
   - `GET /api/v1/jobs/list?domain=files&status=queued`.

## Troubleshooting
- **Pending forever**: worker not running or queue mismatch; confirm `FILES_JOBS_QUEUE` and Jobs backend config.
- **HTTP 404 on download** can indicate a missing artifact or file, a pending export, a different format, or an expired download. Check the response detail and the artifact’s `export_expires_at`.
- **HTTP 409 `export_consumed`** means the one-time download has already been claimed.
- **Failed jobs**: use `POST /api/v1/jobs/retry-now` with `domain=files` (admin) after fixing the underlying issue.

## Recovering asynchronous submissions

For a retried asynchronous `POST /api/v1/files/create`, send the same `Idempotency-Key` header and body. Keys are scoped to the authenticated owner and may contain up to 256 characters. A different valid asynchronous body or a key for a removed artifact returns HTTP 409. Files validates the request before comparing its key. An independent call without the header creates a new artifact. `X-Request-ID` remains a trace identifier.

### PostgreSQL deployment

Run the ordinary Collections schema bootstrap as its migration owner before starting serving processes. The owner migration creates or upgrades the ledger and its forced owner policies in one transaction. The API and worker use the configured content database and ordinary roles without `SUPERUSER` or `BYPASSRLS`. The authenticated request or claimed Job supplies the content owner. Alongside their existing Collections table and sequence grants, apply the following grants in that database, substituting the actual login or group names.

```sql
GRANT USAGE ON SCHEMA public TO files_api, files_worker;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.file_export_handoffs TO files_api, files_worker;
GRANT EXECUTE ON FUNCTION public.file_export_pending_owners() TO files_worker;
```

When both processes use the same serving role, grant that role both sets of privileges. New restricted connections validate the ledger, its policies and the four table privileges. Before starting the worker, connect as its role and run `SELECT * FROM public.file_export_pending_owners()`. An empty result is valid. The migration grants this function to its owner and revokes public execution. It returns only distinct owners with outstanding work, including detached cleanup. The worker performs each reconciliation using that owner’s scope.

The Files worker completes outstanding submissions on startup and checks again every 30 seconds. A temporary write or accounting error leaves the export pending while Jobs schedules retries, up to three after the first attempt. The worker reuses already registered bytes and their charge. An exhausted or invalid job clears the pending export. An eligible admin retry can resume the same artifact when the underlying issue is resolved.

The one-time download and the generated file in managed storage retain separate lifetimes. Consuming the download leaves the registered file and its quota charge until normal storage removal. After an unpublished artifact is deleted or its Job terminates, worker reconciliation removes its partial or complete unpublished files and any matching charge.

## Temporary file cleanup

Each URL export has its own physical filename. Downloads keep the usual attachment name. A download of an older, reusable filename takes a temporary copy so a concurrent refresh can publish safely. Budget temporary disk space for one additional copy of each such download. Interrupted copies become eligible for cleanup after the export deadline or the default download TTL, whichever is later.

Set `FILES_EXPORT_GC_ENABLED=true` to retry pending removal after disk errors, interrupted downloads, hard deletes or purges. `FILES_EXPORT_GC_INTERVAL_SEC` defaults to 3600. The API hides expired and consumed files immediately. A hard delete can report `success=true` with `file_deleted=false` while the owner's database retains the cleanup reference. Correct filesystem permissions or free disk space and let the collector retry. An already absent file releases its reference and adds zero to the deleted-file count.

Run the normal Collections owner migration before starting a restricted PostgreSQL runtime. Restart older file writers during the rollout so all publishers use generation-specific paths.
