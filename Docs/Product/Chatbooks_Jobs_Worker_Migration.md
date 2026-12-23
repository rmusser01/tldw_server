# Chatbooks Jobs Worker Migration (Phase 2)

Status: Complete
Owner: Core Maintainers
Target Release: 0.2.x

## 1. Summary
Move chatbooks async export/import execution onto the core Jobs worker SDK. Jobs become the execution source of truth for chatbooks background processing instead of the in-process worker loop.

## 2. Current State
- Chatbooks enqueues core Jobs rows for async export/import (`domain=chatbooks`, `job_type=export|import`).
- The in-process `_core_worker_loop` exists in `ChatbookService` but is not started in production paths.
- Jobs adapters already map chatbooks status from core Jobs rows.

## 3. Goals
- Provide a standalone Jobs worker for chatbooks export/import.
- Keep API contracts unchanged; async endpoints continue to return job_id.
- Maintain per-user export/import tracking tables and download URL behavior.

## 4. Non-Goals
- Replacing chatbooks DB schema or export/import logic.
- Prompt Studio backend changes.

## 5. Jobs Execution

### 5.1 Job Types & Queues
- `domain`: `chatbooks`
- `queue`: `CHATBOOKS_JOBS_QUEUE` (default `default`)
- `job_type`: `export` or `import`

### 5.2 Payload Fields (export)
```json
{
  "action": "export",
  "chatbooks_job_id": "uuid",
  "name": "E2E Chatbook",
  "description": "...",
  "content_selections": {"note": ["123"]},
  "author": "user",
  "include_media": false,
  "media_quality": "compressed",
  "include_embeddings": false,
  "include_generated_content": true,
  "tags": [],
  "categories": []
}
```

### 5.3 Payload Fields (import)
```json
{
  "action": "import",
  "chatbooks_job_id": "uuid",
  "file_token": "import/backup.chatbook",
  "selection_mode": "all",
  "content_selections": null,
  "conflict_resolution": "skip",
  "prefix_imported": false,
  "import_media": true,
  "import_embeddings": false
}
```

New import jobs use `selection_mode: allowlist` when specific manifest items are requested. An empty allowlist imports zero items. Older jobs with a missing, null or empty `content_selections` and no mode restore all manifest items. Older jobs with a populated selection restore only the listed IDs.

### 5.4 Worker flow and recovery

Both the API-managed worker and the standalone Jobs worker open the submitting owner's Chatbook store. A live Jobs lease authorizes each business claim and terminal update. Redelivery can resume an in-progress import or export. An export builds a private ZIP for its lease and publishes the download under the business job ID. A completed business record supplies the result on a later delivery.

Drain older workers and let their in-flight imports finish before starting the updated worker set. Older workers can still remove an upload while an updated worker is reading it.

Run workers against the same per-owner import, temporary and export directories as the API. The shared filesystem must support native file locking and atomic rename. For archive, OpenWebUI JSON and OpenWebUI SQLite imports, the worker holds a reader lock until the synchronous reader has exited. A retry after an early read failure can reopen the staged file. Once the importer returns, a private result beside the staged imports lets a replacement publish the counts and status without repeating destination writes.

The importer can commit notes, conversations, media and other content independently. A process exit after destination writes begin and before the result is recorded leaves the outcome uncertain. Recovery marks the business job failed with `metadata.import_outcome_uncertain` and retains the staged file. Inspect the destination before submitting a new import, especially with the `rename` conflict policy. Scheduled cleanup preserves this evidence while the failed job record exists. Normal terminal results and explicit cancellation retire the upload once its reader releases it. The maintenance worker also protects queued work, including submissions from older server versions.

## 6. Validation
- Run chatbooks roundtrip E2E in async mode with worker running.
- Ensure download URLs are generated on export completion.

## 7. Run Command
```bash
python -m tldw_Server_API.app.core.Chatbooks.services.jobs_worker
```

## 8. Resolved Questions
- ✅ `_core_worker_loop` removed from `ChatbookService` - standalone `jobs_worker.py` is now the only execution path.
