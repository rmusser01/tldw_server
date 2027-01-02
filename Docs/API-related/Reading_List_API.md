# Reading List API

Reading List endpoints support capture, extraction, organization, import/export, and actions (summarize/TTS).

## Endpoints (MVP)

- `POST /api/v1/reading/save` - save a URL (or inline content)
- `GET /api/v1/reading/items` - list items with filters/search
- `GET /api/v1/reading/items/{id}` - item detail with text/clean_html
- `PATCH /api/v1/reading/items/{id}` - update metadata (status/tags/notes/title)
- `DELETE /api/v1/reading/items/{id}` - soft delete (archived) or hard delete
- `POST /api/v1/reading/items/{id}/summarize` - summarize an item
- `POST /api/v1/reading/items/{id}/tts` - generate TTS audio for an item
- `POST /api/v1/reading/items/{id}/archive` - create an archive snapshot (HTML/MD)
- `POST /api/v1/reading/import` - Pocket/Instapaper import (multipart, async job)
- `GET /api/v1/reading/import/jobs` - list reading import jobs
- `GET /api/v1/reading/import/jobs/{job_id}` - get reading import job status
- `GET /api/v1/reading/export` - JSONL or ZIP export
- `POST /api/v1/reading/digests/schedules` - create a digest schedule
- `GET /api/v1/reading/digests/schedules` - list digest schedules
- `GET /api/v1/reading/digests/schedules/{schedule_id}` - get schedule
- `PATCH /api/v1/reading/digests/schedules/{schedule_id}` - update schedule
- `DELETE /api/v1/reading/digests/schedules/{schedule_id}` - delete schedule
- `GET /api/v1/reading/digests/outputs` - list digest output artifacts

## Core object: ReadingItem

Key fields:
- `id`, `url`, `canonical_url`, `title`
- `status`: `saved|reading|read|archived`
- `processing_status`: `processing|ready`
- `tags`, `favorite`
- `media_id` (link to Media DB when ingested)
- `created_at`, `updated_at`, `read_at`

## Save

`POST /api/v1/reading/save`

Request:
```
{
  "url": "https://example.com/article",
  "title": "Example Article",
  "tags": ["ai", "reading"],
  "notes": "Why it matters"
}
```

Response (ReadingItem):
```
{
  "id": 123,
  "title": "Example Article",
  "url": "https://example.com/article",
  "canonical_url": "https://example.com/article",
  "status": "saved",
  "processing_status": "processing",
  "favorite": false,
  "tags": ["ai", "reading"],
  "created_at": "2025-10-19T09:15:00Z",
  "updated_at": "2025-10-19T09:15:00Z"
}
```

Notes:
- Use `content` in the request body to supply inline text (offline/testing).
- Non-HTML URLs (PDF, EPUB, etc.) are routed into the document ingestion pipeline.

## Manual bookmark sync with Chatbook

A registered Chatbook device can select bookmarks for its authenticated default personal dataset when the home advertises `reading_bookmarks_v1`. The ordinary Reading List API remains the native reader and editor for the home’s copy.

| Method | Endpoint under `/api/v1/sync/reading` | Purpose |
| --- | --- | --- |
| GET | `/readiness` | Inspect the device selection and Collections store epoch for the supplied dataset and device. |
| POST | `/enable` | Select bookmarks for this registered device using the owner epoch returned by readiness. |
| POST | `/scan` | Read a bounded page of native bookmarks using an opaque continuation. A retired identity has a null record. |
| PUT | `/items/{portable_uuid}` | Conditionally create or edit a bookmark with the observed head, owner epoch and retryable mutation UUID. |

For a first link, a registered Chatbook can request a bookmark-only personal home using an empty domain list and the explicit `reading_bookmarks_v1` client-instance flag on profile bootstrap. The server preserves the device’s existing registration. A later general sync enrollment can add its own domains.

Bookmark exchange preserves submitted and canonical URLs, title, summary, freeform note, reading status, favorite, tags and creation, publication and read dates. The server checks the device and owner on every request. Writes commit the native change with its receipt. A stale head or independent URL collision returns 409 and retains both authors’ work. An owner epoch mismatch returns 412. A received URL does not trigger ingestion or extraction.

## Manual Reading List content sync with Chatbook

After bookmark enrollment, a device can explicitly select `reading_content_v1` in Chatbook Settings. The home advertises the feature when native saved searches, Note links and archive controls are enabled. The authenticated content surface uses the same personal dataset, device and Collections owner epoch. Its independently revisioned records cover highlights and their annotations, scoped Note and Media references, saved searches and explicitly kept archive files.

| Method | Endpoint under `/api/v1/sync/reading/content` | Behavior |
| --- | --- | --- |
| GET | `/readiness` | Check the scope and the device's content selection. |
| POST | `/enable` | Record the content choice after bookmark enrollment. |
| POST | `/scan` | Page through child records and return their current heads, held count and continuation. Include `dataset_id`, `device_id` and `owner_epoch`. |
| PUT | `/items/{id}` | Submit one complete versioned record with an expected head and a mutation UUID. A stale write returns 409. |
| PUT / GET | `/items/{id}/bytes` | Upload or download the kept file for this exact head and scope. The descriptor contains the media type, length and SHA-256. |

A missing Note or Media target stays pending until the same dataset maps it. Unknown search clauses and highlight anchors remain available in their original form. Uploaded files become readable through the ordinary outputs endpoint after length and digest verification. The previous output remains readable during an interrupted replacement. Ordinary Reading List retirement preserves other devices' existing records. The companion guide is `tldw_chatbook/Docs/Development/Reading-List-sync.md`. [Content ownership and recovery](../ADR/318-reading-list-content-sync.md)

## Highlights

`POST /api/v1/reading/items/{id}/highlight` accepts a required `quote` and an optional body `item_id`. A supplied ID must match the URL or the endpoint returns 422. An item outside the reader’s Reading List returns 404. An existing item with no captured text can still receive a quote.

With `anchor_strategy: "exact_offset"`, supply a zero-based `start_offset`. The optional `end_offset` is exclusive. A span that disagrees with known text returns 422. The default `fuzzy_quote` strategy can relocate the quote. If the quote is absent from known text, the response reports `state: "stale"` with null offsets. Hard-deleting an item removes its highlights.

## List

`GET /api/v1/reading/items`

Filters: `q`, `tags`, `status`, `favorite`, `domain`, pagination (`page`/`size`), `offset`/`limit`, and `sort`.

Sort options: `updated_desc` (default), `updated_asc`, `created_desc`, `created_asc`, `title_asc`, `title_desc`, `relevance`.

Example:
```
GET /api/v1/reading/items?status=saved&tags=ai&favorite=true&q=vector&sort=updated_desc&limit=20&offset=0
```

Response:
```
{
  "items": [...],
  "total": 42,
  "page": 1,
  "size": 20,
  "offset": 0,
  "limit": 20
}
```

### Unified items

`GET /api/v1/items` checks Collections first. If no rows match, a query with `job_id`, `run_id`, `origin`, `status_filter` or `favorite` returns an empty page. Other queries can fall back to saved media. The `domain` filter matches the URL hostname before counting and paging, excluding media without a hostname.

Saved media items and output templates use the latest active version’s analysis and publication metadata. With no analysis, the summary uses up to 500 characters of the media text and adds `...` when truncated.

## Detail

`GET /api/v1/reading/items/{id}`

Response (ReadingItemDetail) includes:
- `text` (plain text)
- `clean_html` (sanitized HTML)
- `metadata` (extra fields like `reading_time_seconds`, `media_uuid`)

## Update

`PATCH /api/v1/reading/items/{id}`

A supplied `tags` array replaces the item’s tags. An empty array clears them, and omitting `tags` preserves the current set. The item fields, tag links and search update commit together. Item detail reads return fields and tags from the same committed version. A storage failure returns HTTP 500 and preserves the previous item.

`POST /api/v1/items/bulk` and its `/api/v1/reading/items/bulk` alias also support `add_tags`, `remove_tags` and `replace_tags`. Each item gets its own result. A failed item leaves its previous tags intact, while successful items in the same request keep their edits.

On the first Collections startup after this upgrade, a SQLite database with a search index rebuilds it from the stored items and tag links. This one-time repair also restores older missing or stale search entries. An interruption rolls back the repair, and the next startup retries it.

Request:
```
{
  "status": "read",
  "favorite": true,
  "tags": ["ai", "priority"],
  "notes": "Follow up later"
}
```

Response: updated ReadingItem.

## Editing annotations

Both annotation endpoints accept partial edits. An omitted field keeps its stored value. An empty object returns the existing annotation.

| Endpoint | Fields that accept `null` to clear | Fields that keep their value on `null` | Read back |
| --- | --- | --- | --- |
| `PATCH /api/v1/reading/highlights/{id}` | `note`, `color` | `state` | `GET /api/v1/reading/items/{item_id}/highlights` |
| `PUT /api/v1/media/{media_id}/annotations/{annotation_id}` | `note` | `text`, `color` | `GET /api/v1/media/{media_id}/annotations` |

For example, `{"note": null}` clears the note while preserving the highlight text and color. On the reading endpoint, a request that changes a stored value can create a companion activity event for an opted-in user. An empty or unchanged edit creates no event.

## Delete

`DELETE /api/v1/reading/items/{id}`

- Soft delete (default) marks the item as `archived`.
- Hard delete: `?hard=true`.

Response:
```
{ "status": "archived", "item_id": 123, "hard": false }
```

## Summarize

`POST /api/v1/reading/items/{id}/summarize`

Request:
```
{
  "provider": "openai",
  "model": "gpt-4o",
  "prompt": "Summarize for a product brief."
}
```

Response:
```
{
  "item_id": 123,
  "summary": "Short summary text...",
  "provider": "openai",
  "model": "gpt-4o",
  "citations": [
    {
      "item_id": 123,
      "url": "https://example.com/article",
      "canonical_url": "https://example.com/article",
      "title": "Example Article",
      "source": "reading"
    }
  ],
  "generated_at": "2025-10-19T09:20:00Z"
}
```

## TTS

`POST /api/v1/reading/items/{id}/tts`

Request:
```
{
  "model": "kokoro",
  "voice": "af_heart",
  "response_format": "mp3",
  "stream": true,
  "text_source": "text",
  "max_chars": 12000
}
```

Response:
- Streaming audio bytes (Content-Type based on `response_format`)
- Non-streaming mode returns raw bytes in the response body

## Import (Async)

`POST /api/v1/reading/import` (multipart)

Form fields:
- `file`: Pocket JSON or Instapaper CSV
- `source`: `auto|pocket|instapaper`
- `merge_tags`: `true|false`

Example:
```
multipart form
  file = (pocket.json)
  source = pocket
  merge_tags = true
```

Response (202 Accepted):
```
{
  "job_id": 42,
  "job_uuid": "b7fbd5a0-3b37-4a2d-b6c2-0d0b9d3a6c1c",
  "status": "queued"
}
```

Import normalization behavior:
- Imports compare canonical URLs. The scheme and host are case-insensitive. The path, query parameter names, and query values retain their case. Default ports, fragments, and known tracking parameters are removed.
- Equivalent URLs in one import batch are merged with tag union and strongest status precedence (`read > archived > reading > saved`).
- Missing titles are backfilled from URL path/domain.
- If merged status is `read` and no timestamp is provided, `read_at` is set automatically.

## Reading Digests

At startup and on each rescan, the scheduler restores enabled schedules across every owner's tenants. If a storage read fails, it keeps that owner's existing timers and retries on the next scan. The list endpoint shows schedules for the signed-in user and current tenant.

If you disable a schedule before the scheduler claims a run, the scheduler leaves the next run time and run history unchanged. Disabling a schedule does not cancel a job already queued.

### Create schedule

`POST /api/v1/reading/digests/schedules`

Request:
```
{
  "name": "Morning Digest",
  "cron": "0 8 * * *",
  "timezone": "UTC",
  "format": "md",
  "filters": {
    "status": ["saved", "reading"],
    "tags": ["ai"],
    "limit": 50
  }
}
```

Optional suggestions block:
```
{
  "filters": {
    "status": ["saved"],
    "tags": ["ai"],
    "limit": 50,
    "suggestions": {
      "enabled": true,
      "limit": 5,
      "status": ["saved", "reading"],
      "exclude_tags": ["ignore"],
      "max_age_days": 90,
      "include_read": false,
      "include_archived": false
    }
  }
}
```

Response:
```
{ "id": "5a6f0e9d3d1b4b2f8c3d5a9c7b1a2e3f" }
```

### List schedules

`GET /api/v1/reading/digests/schedules`

Response:
```
[
  {
    "id": "5a6f0e9d3d1b4b2f8c3d5a9c7b1a2e3f",
    "name": "Morning Digest",
    "cron": "0 8 * * *",
    "timezone": "UTC",
    "enabled": true,
    "require_online": false,
    "format": "md",
    "filters": {
      "status": ["saved", "reading"],
      "tags": ["ai"],
      "limit": 50
    },
    "last_run_at": null,
    "next_run_at": "2025-10-20T08:00:00+00:00"
  }
]
```

### Digest suggestions (optional)

If `filters.suggestions.enabled` is true, the digest job adds a `suggestions` list to the template context.

Fields:
- `enabled`: turn suggestions on/off.
- `limit`: max suggestions (default 5).
- `status`: candidate statuses (default `["saved", "reading"]`).
- `exclude_tags`: tags to exclude from suggestions.
- `max_age_days`: drop items older than N days.
- `include_read`: allow `read` items even if status list excludes them.
- `include_archived`: allow `archived` items even if status list excludes them.

### Digest template context

The output template receives:
- `items`: digest items.
- `item_count`: number of digest items.
- `filters`: the schedule filters.
- `suggestions`: suggestion items (optional).
- `suggestions_meta`: `{count, scores, reasons}` keyed by item id (optional).

Sample template snippet:
```
{% if suggestions %}
## Suggested reads
{% for item in suggestions %}
- {{ item.title }} ({{ item.url }})
{% endfor %}
{% endif %}
```

### List digest outputs

Each archive and digest has its own output ID and file, including revisions created in the same second. Use the returned download URL for that revision. If an active output already has the requested title and format, the new output title includes a short suffix. Downloads by the original title continue to serve the first output.

When a worker receives the same digest job again, it returns the original active output ID and item count. Changes to the Reading List or schedule apply to the next job. If two workers render the same job concurrently, both use the first committed output and the other worker discards its candidate file.

`GET /api/v1/reading/digests/outputs`

Use `schedule_id` to filter the owner's active digest outputs before paging.
`total` counts all matching outputs. Pages use `limit` (default 50, maximum 200)
and `offset` (default 0), newest first with larger IDs first on a tie.
Outputs with missing or unreadable metadata remain in the unfiltered list.
The legacy filter `schedule_id=None` includes outputs without a recorded schedule ID.
On PostgreSQL 13–15, filtering by schedule requires PL/pgSQL and permission to
create temporary objects. A session-local function handles malformed legacy
metadata. PostgreSQL 16 and later use built-in validation.

Response:
```
{
  "items": [
    {
      "output_id": 11,
      "title": "Morning Digest",
      "format": "md",
      "created_at": "2025-10-20T08:00:01Z",
      "download_url": "/api/v1/outputs/11/download",
      "schedule_id": "5a6f0e9d3d1b4b2f8c3d5a9c7b1a2e3f",
      "item_count": 42
    }
  ],
  "total": 1,
  "limit": 50,
  "offset": 0
}
```

Notes:
- Output metadata includes `suggestions_count`, `suggestions_item_ids`, and `suggestions_config` when enabled.

### Purge outputs for the signed-in user

Digest files use the shared Outputs API. `POST /api/v1/outputs/purge` applies to all outputs belonging to the signed-in user. An output is eligible when its retention deadline has passed or its soft deletion has reached `soft_deleted_grace_days` (default 30). Both boundaries are inclusive. Explicit UTC offsets are honored, and timestamps without an offset use UTC.

For newly admitted outputs, set `include_retention` to `false` to purge only aged soft deletions. Set `delete_files` to `true` to remove the associated files as well. To enable automatic purging, set `OUTPUTS_PURGE_ENABLED=true`. The scheduler uses `OUTPUTS_PURGE_GRACE_DAYS` (default 30) and keeps files unless `OUTPUTS_PURGE_DELETE_FILES=true`.

A purge rechecks each deadline before starting work. An accepted retention extension protects an output until its new deadline. An admitted cleanup disappears from normal output reads. Both manual and scheduled purges clear links from the affected owner’s live TTS history entries. If Media is unavailable, a later purge retries using the original file policy. An owner who has never stored history can purge without creating a Media database. The response counts rows removed and files actually unlinked during that call. A missing file already satisfies removal. A keep-files request preserves the same file generation for other outputs that share it. After a temporary failure to identify a file, its live retention can still be renewed. Historical paths outside the owner’s output directory stay protected.

## Import Jobs

`GET /api/v1/reading/import/jobs`

Response:
```
{
  "jobs": [
    {
      "job_id": 42,
      "job_uuid": "b7fbd5a0-3b37-4a2d-b6c2-0d0b9d3a6c1c",
      "status": "completed",
      "created_at": "2025-10-19T09:15:00Z",
      "completed_at": "2025-10-19T09:15:05Z",
      "result": {
        "source": "pocket",
        "imported": 12,
        "updated": 3,
        "skipped": 1,
        "errors": []
      }
    }
  ],
  "total": 1,
  "limit": 50,
  "offset": 0
}
```

`GET /api/v1/reading/import/jobs/{job_id}`

Response:
```
{
  "job_id": 42,
  "job_uuid": "b7fbd5a0-3b37-4a2d-b6c2-0d0b9d3a6c1c",
  "status": "completed",
  "created_at": "2025-10-19T09:15:00Z",
  "completed_at": "2025-10-19T09:15:05Z",
  "result": {
    "source": "pocket",
    "imported": 12,
    "updated": 3,
    "skipped": 1,
    "errors": []
  }
}
```

## Export

`GET /api/v1/reading/export`

Query params:
- `format`: `jsonl` (default) or `zip`
- filters: `status`, `tags`, `favorite`, `q`, `domain`
- `page` starts at 1. The default `size` is 1,000 and the maximum is 10,000.
- `include_metadata` and `include_notes` default to true. `include_clean_html`,
  `include_text` and `include_highlights` default to false.

Both formats use the same filtered page and ordering as the Reading List.
The server selects the page's IDs once and reads content in batches. Edits made
before a batch loads can appear in it, and removed items are skipped. JSONL
streams as the server reads each batch. ZIP contains the same UTF-8 lines in
`reading_export.jsonl` and starts downloading once the archive is complete.

JSONL line example:
```
{"id":123,"url":"https://example.com/article","canonical_url":"https://example.com/article","domain":"example.com","title":"Example Article","summary":"...","notes":null,"status":"saved","favorite":0,"tags":["ai"],"created_at":"2025-10-19T09:15:00Z","updated_at":"2025-10-19T09:15:00Z","read_at":null,"published_at":null,"origin_type":"manual","metadata":{"import_source":"pocket"}}
```

## Archive

`POST /api/v1/reading/items/{id}/archive/select` selects an existing Reading archive for the article. Supply the numeric `output_id` and the article's exact `expected_item_created_at` from the ordinary item reader. The action verifies the file and its relationship to the item and returns the existing output ID, download URL, media type, size and SHA-256. This also lets an owner deliberately select a standalone archive saved by an older server. The file and its retention period are preserved.

`POST /api/v1/reading/items/{id}/archive`

Request:
```
{
  "format": "html",
  "source": "auto",
  "retention_days": 30
}
```

Response:
```
{
  "output_id": 101,
  "title": "Example Article (archive 20251021_120000)",
  "format": "html",
  "storage_path": "reading_archive_123_example_article_20251021_120000_v07ct08x.html",
  "created_at": "2025-10-21T12:00:00+00:00",
  "retention_until": "2025-11-20T12:00:00+00:00",
  "download_url": "/api/v1/outputs/101/download"
}
```
