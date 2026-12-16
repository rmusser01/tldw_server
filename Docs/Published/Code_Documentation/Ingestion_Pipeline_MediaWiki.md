# MediaWiki Dump Ingestion Pipeline

## Overview

Processes MediaWiki XML dumps and yields structured events: total count, per-page results, and summary. Supports optional persistence to the primary DB and vector store. Includes checkpointing to resume after interruption.

## Primary Function

Module: `tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki`

- `import_mediawiki_dump(file_path, wiki_name, namespaces=None, skip_redirects=False, chunk_options_override=None, progress_callback=None, store_to_db=True, store_to_vector_db=True, api_name_vector_db=None, api_key_vector_db=None) -> Iterator[Dict[str, Any]]`

### Parameters (selected)

- file_path: path to a `.xml`, `.xml.bz2`, or `.xml.gz` dump. Compressed files are supported transparently; the importer detects and streams decompression (gzip/bzip2) without loading the entire file in memory.
- wiki_name: name used in URLs/collection naming; sanitized to avoid path issues.
- namespaces: list of namespace IDs to include (e.g., `[0]` for main/articles).
- skip_redirects: ignore redirect pages.
- chunk_options_override: currently only `max_size` is honored by the module-local chunker; other keys (e.g., `method`, `overlap`) are ignored here.
- store_to_db: persist via a real DB instance - e.g., `db = create_media_database(client_id="mediawiki_import"); db.add_media_with_keywords(...)` - with `media_type="mediawiki_page"` and URL `mediawiki:{wiki_name}:{quoted_title}`.
- store_to_vector_db: generate embeddings and persist page chunks to ChromaDB (per-user collection).

### Event Stream

The iterator yields dicts with the following `type` fields:

- `progress_total`: `{ "type": "progress_total", "total_pages": int | None, "message": str }` (`None` while streaming single-pass; integer total when no revision items are emitted)
- `progress_item`: `{ "type": "progress_item", "status": str, "title": str, "page_id": int, "progress_percent": float | None }`
- `item_result`: `{ "type": "item_result", "data": { title, content, chunks, media_id?, message, status, ... }, "progress_percent": float | None }`
- `summary`: `{ "type": "summary", "total_pages": int, "message": str }`
- `error`: `{ "type": "error", "message": str }`

Note: The ephemeral endpoint validates `item_result.data` against `ProcessedMediaWikiPage`. Validation failures are streamed as `{ "type": "validation_error", ... }` lines.

A historical page produces one item per revision. The importer streams in a single pass, emitting indeterminate progress (`total_pages: None`, `progress_percent: None`) while streaming and reporting the exact eligible page count after namespace and redirect filtering in the final `summary`. A page increments the completed page count only on its last revision. An eligible page with no revisions counts toward the summary and emits no item. Ingest checkpoints record the consecutive completed revision count scoped to the import key so resume restarts strictly from the first unfinished revision.

## Example (Ephemeral)

```python
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki.Media_Wiki import import_mediawiki_dump

events = import_mediawiki_dump(
    file_path="/abs/path/to/enwiki-latest-pages-articles.xml",
    wiki_name="enwiki",
    namespaces=[0],
    skip_redirects=True,
    chunk_options_override={"max_size": 1500},  # only max_size is used here
    store_to_db=False,
    store_to_vector_db=False,
)
for ev in events:
    print(ev.get("type"), ev.get("message") or ev.get("data", {}).get("title"))
```

## Endpoint Integration

- `POST /api/v1/media/mediawiki/ingest-dump`: saves upload to temp, streams iterator with `store_to_db=True`, `store_to_vector_db=True` as NDJSON.
- `POST /api/v1/media/mediawiki/process-dump`: ephemeral processing; streams validated `ProcessedMediaWikiPage` items as NDJSON (plus `progress_*`, `summary`, `error`, `validation_error`).

Each stream parses the dump in a single pass and pulls one NDJSON result per network send on a dedicated worker. A disconnect prevents further reads or storage stages. An in-flight filesystem or provider call can finish before cleanup removes the staged file.

Accepted form fields for both endpoints:
- `wiki_name` (str, required)
- `namespaces_str` (str, optional, e.g., `"0,1"`)
- `skip_redirects` (bool, default `true`)
- `chunk_max_size` (int, default from config; used as `max_size`)
- `api_name_vector_db` / `api_key_vector_db` (optional; override the configured embeddings provider/model and API key when vector storage is enabled)

### curl Examples

Ingest and persist (streams NDJSON):

```bash
curl -N -s \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Accept: application/x-ndjson" \
  -F "wiki_name=enwiki" \
  -F "namespaces_str=0" \
  -F "skip_redirects=true" \
  -F "chunk_max_size=1500" \
  -F "dump_file=@/abs/path/enwiki-latest-pages-articles.xml.bz2;type=application/x-bzip2" \
  http://127.0.0.1:8000/api/v1/media/mediawiki/ingest-dump
```

Process only (no persistence; streams validated page objects as NDJSON):

```bash
curl -N -s \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Accept: application/x-ndjson" \
  -F "wiki_name=enwiki" \
  -F "namespaces_str=0" \
  -F "skip_redirects=true" \
  -F "chunk_max_size=1500" \
  -F "dump_file=@/abs/path/enwiki-latest-pages-articles.xml.gz;type=application/gzip" \
  http://127.0.0.1:8000/api/v1/media/mediawiki/process-dump
```

## Chunking Behavior

- Uses a module-local, section-aware chunker (`optimized_chunking`) that splits on MediaWiki headings and respects `max_size`.
- This path does not yet use the unified v2 chunker; only `max_size` is effective in `chunk_options_override`.

## Dependencies & Config

- Requires `mwxml` (dump parsing) and `mwparserfromhell` (wikitext to plain text).
- Configuration: `tldw_Server_API/Config_Files/mediawiki_import_config.yaml` (e.g., `chunking.default_size` is used as the fallback for `max_size`).
- Persistent imports save a revision count under `./checkpoints/`. The key includes the owner and tenant scope, upload bytes, wiki name, selected namespaces, redirect filter and requested vector target, including its effective storage root. Reuploading the same bytes under a different filename resumes the same import. A changed dump, including a recompressed upload, starts from the beginning.
- Ingest writes through the authenticated user’s Media DB session. Both shared and fallback Chroma managers use that owner under the canonical `USER_DB_BASE_DIR`. Changing the vector root starts a new import. Older vector checkpoints without a root are left intact and replay starts from the beginning.
- A matching import holds a local cross-process file lock. A simultaneous request for the same work receives a retryable stream error. Separate imports can run together. Native locks release when their process exits. The empty `.lock` file stays available for later owners.
- Direct callers that inject a custom writer can pass `checkpoint_identity_scope` to identify its destination. Native Media writers expose their owner. An opaque custom writer without an identity reprocesses each submission. Ephemeral processing uses no checkpoint storage.
- Filename/path validation and sanitization are built into the module (see `validate_file_path`, `sanitize_wiki_name`, `get_safe_checkpoint_path`).

## Security & Validation

- Filenames: endpoints sanitize uploaded filenames using `sanitize_filename` before writing to a temporary directory managed by `TempDirManager`.
- Wiki name: sanitized by `sanitize_wiki_name` (alphanumeric, underscore, hyphen, spaces only; spaces converted to underscores; length-limited; path traversal patterns rejected).
- Path validation: `validate_file_path` resolves the provided path, ensures it exists, is a regular file, rejects symlinks escaping the allowed directory, and enforces directory containment. If `allowed_dir` is not provided, it defaults to the current working directory.
- Endpoint note: uploads are saved under an OS temporary directory. If you reuse `import_mediawiki_dump` in custom scripts or alternate servers where the temp path is outside your working directory, ensure your working directory permits access or pass a suitable `allowed_dir` when validating paths in your integration layer.

## Error Handling & Notes

- Resumption skips only the consecutive revisions already stored with all requested outputs. If a primary or vector write fails, later revisions can still run. The final `summary` reports `status` as `partial` or `failed` and includes `failed_revisions`. Retrying begins at the first incomplete revision, so subsequent successful writes may be repeated. A successful import removes its revision cursor.
- Older page-ID checkpoints cannot identify a dump, its filters or the last completed revision. The importer preserves those files and safely replays the dump from the start. Media keeps its existing page-URL and non-overwrite behavior on replay. An unchanged primary record emits no timestamp-only version or sync event.
- Vector store integration generates embeddings via the configured provider/model and writes chunk vectors to ChromaDB.
- Streaming responses use `application/x-ndjson` with one JSON object per line.
- Security hardening is covered by tests: see `tldw_Server_API/tests/test_mediawiki_security.py`.

## NDJSON Sample Output

Example lines you may see in the stream (truncated for brevity):

```ndjson
{"type":"progress_total","total_pages":1234,"message":"Found 1234 pages to process for 'enwiki'."}
{"type":"progress_item","status":"skipped_checkpoint","title":"Main Page","page_id":1,"progress_percent":0.001}
{"type":"item_result","data":{"title":"Alan Turing","content":"Alan Mathison Turing was...","namespace":0,"page_id":12345,"revision_id":67890,"timestamp":"2024-10-08T12:34:56+00:00","chunks":[{"text":"Alan Turing was..."}],"media_id":42,"message":"OK","status":"Success"},"progress_percent":0.42}
{"type":"validation_error","title":"Some Page","page_id":555,"detail":[{"loc":["content"],"msg":"field required","type":"value_error.missing"}]}
{"type":"summary","message":"Successfully processed MediaWiki dump: enwiki. Processed 1200/1234 pages."}
```

For the ephemeral endpoint (`/mediawiki/process-dump`), validated page objects are streamed without the wrapper `type=item_result`. Example line:

```ndjson
{"title":"Alan Turing","content":"Alan Mathison Turing was...","namespace":0,"page_id":12345,"revision_id":67890,"timestamp":"2024-10-08T12:34:56+00:00","chunks":[{"text":"Alan Turing was..."}],"media_id":null,"message":null,"status":"Success","error_message":null}
```
