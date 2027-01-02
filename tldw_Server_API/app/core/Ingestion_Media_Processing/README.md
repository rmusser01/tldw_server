# Ingestion_Media_Processing

The ingestion and media processing hub for video, audio, PDF, EPUB, documents (txt/md/html/xml/docx/rtf), email, and MediaWiki dumps. Processors are DB‑agnostic: they validate inputs, extract content/metadata, optionally chunk and analyze, and return structured results. FastAPI endpoints handle auth, quotas/rate‑limits, and persistence.


## Video request and transfer limits

`[Media-Processing] max_video_inputs` defaults to 100. Each upload, direct input
or playlist reserves a position. Additional playlist entries share the remaining
positions across the request. Duplicate and unusable entries consume discovery
positions. When a request includes a playlist, the first occurrence of each
YouTube video ID determines its position in the processing order.

`POST /api/v1/media/process-videos` and playlist expansion for audio or video
on `POST /api/v1/media/add` reject the entire over-limit batch with HTTP 413.
The error gives the configured limit and the minimum required count. Discovery
reads at most one extra position to detect overflow. No partial batch starts.
Use `POST /api/v1/media/playlists/preflight` to preview entries and submit
smaller groups of selected video URLs.

`max_video_file_size_mb` and `max_audio_file_size_mb` apply separately to the
combined downloaded stream bytes and the final media file. Native fragments
are downloaded serially with a bounded buffer. An overflow is stopped at the
progress callback, so the last block can cross the threshold. Conversion may
temporarily keep source and output files together. Retries can resume in the
same transfer, and isolated staging is removed on exit. The owner's storage
quota is still checked against the finalized file before processing.

## 1. Descriptive of Current Feature Set

- Purpose: Safe, pluggable ingestion for heterogeneous media; consistent outputs for downstream RAG, search, and storage.
- Capabilities:
  - Video/audio: yt‑dlp downloads; ffmpeg conversion; STT via faster‑whisper and NVIDIA NeMo/Parakeet; optional diarization/VAD; timestamps; batch processing.
  - PDFs: PyMuPDF/pymupdf4llm and Docling parsing; optional OCR (Tesseract, dots.ocr, POINTS-Reader, HunyuanOCR, Nemotron-Parse) and VLM table extraction; robust metadata extraction.
  - Documents: txt/md/html/xml/docx/rtf conversion (pandoc for RTF/DOCX); HTML/XML sanitized; consistent text output.
  - Books: EPUB extraction; TOC → Markdown; bulk ZIP of EPUBs.
  - MediaWiki: streaming dump parsing with NDJSON events; optional persistence and checkpointing.
  - Email: RFC822/mbox/PST/OST parsing; header/body extraction.
  - Claims extraction: optional ingestion‑time claims from chunks for downstream evaluation.
  - Streaming STT: real‑time WebSocket audio transcription.
- Inputs/Outputs:
  - Inputs: file uploads (multipart), URLs, bytes/paths for library calls.
  - Outputs: dict aligned to MediaItemProcessResponse: `status`, `input_ref`, `processing_source`, `media_type`, `metadata`, `content` or `segments`, `chunks`, `analysis`, `analysis_details`, `keywords`, `warnings`, `error`.
- Related Endpoints (examples):
  - `tldw_Server_API/app/api/v1/endpoints/media/process_pdfs.py` - POST `/api/v1/media/process-pdfs`
  - `tldw_Server_API/app/api/v1/endpoints/media/process_documents.py` - POST `/api/v1/media/process-documents`
  - `tldw_Server_API/app/api/v1/endpoints/media/process_audios.py` - POST `/api/v1/media/process-audios`
  - `tldw_Server_API/app/api/v1/endpoints/media/process_videos.py` - POST `/api/v1/media/process-videos`
  - `tldw_Server_API/app/api/v1/endpoints/media/process_ebooks.py` - POST `/api/v1/media/process-ebooks`
  - `tldw_Server_API/app/api/v1/endpoints/media/process_mediawiki.py` - POST `/api/v1/media/mediawiki/process-dump` (ephemeral stream) and `/api/v1/media/mediawiki/ingest-dump` (persist)
  - `tldw_Server_API/app/api/v1/endpoints/audio/audio_transcriptions.py` - POST `/api/v1/audio/transcriptions` (file STT)
  - `tldw_Server_API/app/api/v1/endpoints/audio/audio_streaming.py` - WS `/api/v1/audio/stream/transcribe` (real-time STT)

### Email child persistence

Loose attachments use a scoped Media DB session per child. Archive children share one worker for the archive, including nested attachments. Both use the same Media write and read back the accepted version for the optional native email graph. If an overwrite is declined, the graph keeps the stored body and metadata. An archive graph failure rolls back that graph transaction while preserving accepted Media rows.

### Reprocessing stored media

`POST /api/v1/media/{media_id}/reprocess` publishes replacement chunks and processing state together. If the media changes while chunking, the request returns HTTP 409. Retry to process the current revision. A storage failure preserves the previous chunks and processing state.

Blank source content returns HTTP 422. If a chunker produces zero usable chunks from nonblank content, the request succeeds with `chunks_created: 0` and clears the previous chunks. An embeddings-only request keeps existing chunks. Requested embedding deletion and regeneration begin after the database commit.

## 2. Technical Details of Features

- Architecture & Data Flow:
  - Processors are pure functions where feasible; DB write boundaries are at the API layer. Media is validated → normalized → parsed → chunked (optional) → analyzed (optional) → result dict.
  - Chunking integrates with `app/core/Chunking` for consistent strategies and metadata.
  - OCR/VLM are pluggable via registries; backends are optional and auto‑detected.
  - For Docling VLM, `vlm_max_pages` limits conversion to the first requested pages during PDF ingestion and retrieval. Older converters receive a temporary PDF containing only those pages. The VLM summary counts converted pages even when they contain no detections. A truncated or partially converted document remains incomplete. Markdown-only images retain an unknown page.
  - `GET /api/v1/vlm/backends` reports installed provider modules without initializing the runtimes. Backend selection verifies the imports before use.
  - Each worker lazily retains up to two VLM resources across PDF ingestion and retrieval. Docling reuses its default converter. The table detector uses the effective `VLM_TABLE_MODEL_NAME`, `VLM_TABLE_REVISION` and `VLM_TABLE_THRESHOLD` as its key. Requests sharing a key run inference serially. Other keys can run concurrently and evict the least recently used idle resource, waiting if both slots are busy. Failed loads can retry. Shutdown releases idle resources immediately and active resources after their last call.
- Key Classes/Functions (entry points):
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/PDF/PDF_Processing_Lib.py:202` — `process_pdf(...)`
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/Plaintext/Plaintext_Files.py:264` — `process_document_content(...)`
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Files.py:325` — `process_audio_files(...)`
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/Video/Video_DL_Ingestion_Lib.py:771` — `process_videos(...)`
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/Books/Book_Processing_Lib.py:1` — EPUB helpers incl. `process_epub(...)`
  - `tldw_Server_API/app/core/Ingestion_Media_Processing/MediaWiki/Media_Wiki.py:636` — `import_mediawiki_dump(...)` (yields progress/events)
- Schemas (requests/responses):
  - `tldw_Server_API/app/api/v1/schemas/media_request_models.py:1`
  - `tldw_Server_API/app/api/v1/schemas/media_response_models.py:1`
- Validation & Security:
  - Upload gate: `tldw_Server_API/app/core/Ingestion_Media_Processing/Upload_Sink.py:1` via `FileValidator` (puremagic/python‑magic fallback), MIME/extension allowlists, size caps, optional YARA scanning, safe ZIP/TAR extraction with nesting/size limits.
  - API dependency: `tldw_Server_API/app/api/v1/API_Deps/validations_deps.py:1` provides a singleton validator.
  - Hardened parsers for XML/HTML; executables/scripts blocked by default.
  - PDF, ebook, document, and code URL batches reserve their output names before writing. For example, if `report.pdf` exists, the next download uses `report_1.pdf`. Failed or cancelled writes remove their own incomplete file.
  - SSRF guard: outbound media URLs are checked against egress policy before download (audio/video + document-like URLs).
    In tests, hostname-based DNS checks are relaxed to avoid flaky resolution; literal IP checks remain enforced.
- Configuration:
  - Env vars: `MAGIC_FILE_PATH` (libmagic), `YARA_RULES_PATH` (malware rules); set via `.env`/env.
  - OCR backends (env): `OCR_PAGE_CONCURRENCY` and backend-specific settings. Nemotron-Parse uses:
    `NEMOTRON_MODE`, `NEMOTRON_PROMPT`, `NEMOTRON_VLLM_URL`, `NEMOTRON_VLLM_MODEL`,
    `NEMOTRON_VLLM_TIMEOUT`, `NEMOTRON_VLLM_USE_DATA_URL`, `NEMOTRON_MODEL_PATH`,
    `NEMOTRON_DEVICE`, `NEMOTRON_DTYPE`, `NEMOTRON_MAX_NEW_TOKENS`, `NEMOTRON_TEMPERATURE`,
    `NEMOTRON_REPETITION_PENALTY`, `NEMOTRON_TOP_P`, `NEMOTRON_TOP_K`, `NEMOTRON_DO_SAMPLE`,
    `NEMOTRON_SKIP_SPECIAL_TOKENS`, `NEMOTRON_TEXT_FORMAT`, `NEMOTRON_TABLE_FORMAT`,
    `NEMOTRON_KEEP_RAW_OUTPUT`, `NEMOTRON_RESIZE_MODE`, `NEMOTRON_POSTPROCESSOR_MODULE`.
    `NEMOTRON_SKIP_SPECIAL_TOKENS` defaults to false to preserve layout tags for structured output.
  - Request-level OCR params (per job): `ocr_output_format` and `ocr_prompt_preset` influence structured OCR output and prompt selection when supported by the backend; env defaults are used if these are omitted.
  - `loaded_config_data['media_processing']` keys honored by validator, e.g.: `max_audio_file_size_mb`, `max_video_file_size_mb`, `max_document_file_size_mb`, `max_archive_file_size_mb`, `max_archive_internal_files`, `max_archive_uncompressed_size_mb`, `max_archive_member_uncompressed_size_mb`, `max_archive_nesting_depth`, `yara_fail_open`.
  - In `[Media-Processing]`, a missing or malformed PDF, audio or video timeout uses its own default (300, 600 or 1200 seconds). A blank or malformed value emits a warning identifying the option without its contents. Other settings, including the chat provider and Redis connection, keep their configured values.
  - Missing upload, archive and kept-video limits retain their existing defaults. An explicitly blank or non-integer limit stops settings assembly with the section and option name. Correct the setting and reload configuration before retrying.
  - Chunking defaults via `chunking_config` in config; see `app/core/Chunking/__init__.py:1`.
- Concurrency & Performance:
  - Batch processing for audio/video lists; temp directories for large artifacts; ffmpeg pipelines.
  - Chunking supports adaptive/multi‑level strategies; STT supports VAD/diarization.
  - Rate limits/quotas enforced at endpoints (RBAC scopes + limiter hooks).
- Error Handling:
  - Functions collect non‑fatal issues in `warnings`; fatal errors set `status='Error'` with `error` details. Endpoint maps exceptions to HTTP status with consistent messages.
- Security:
  - Media ingestion endpoints enforce claim-first `RequirePermission(MEDIA_CREATE)` + `rbac_rate_limit('media.create')`; API keys/JWTs required. Never accept client‑supplied provider API keys; providers are resolved server‑side.


## 3. Developer‑Related/Relevant Information for Contributors

- Folder Structure:
  - `Audio/`, `Video/`, `PDF/`, `Books/`, `Plaintext/`, `MediaWiki/`, `Email/`, `OCR/`, `VLM/`, `Claims/`, plus `Upload_Sink.py`, `Media_Update_lib.py`, `XML_Ingestion_Lib.py`.
- Extension Points:
  - Add a new pipeline folder with a `process_*` entry that returns the standard result dict.
  - Register new OCR/VLM backends under `OCR/backends` or `VLM/backends`; expose via registry.
  - If supporting new file types, extend allowlists in `Upload_Sink.py` and update `EXT_TO_MEDIA_TYPE_KEY`.
  - Wire a new endpoint in the `tldw_Server_API/app/api/v1/endpoints/media/` package and add Pydantic models in schemas.
- Coding Patterns:
  - Keep processors DB‑agnostic; delegate persistence to API layer (`DB_Management`).
  - Use `loguru` via `app/core/Utils/Utils.py` helpers; return predictable result keys.
  - Respect config via `app/core/config.py`; do not log secrets.
- Tests:
  - Endpoint tests: `tldw_Server_API/tests/Media_Ingestion_Modification/test_media_processing.py:354`, `.../test_add_media_endpoint.py:56` and related.
  - MediaWiki: `tldw_Server_API/tests/test_mediawiki_ephemeral_smoke.py:2`, `tldw_Server_API/tests/test_mediawiki_security.py:2`.
  - Use markers `unit`/`integration`; mock external downloads (yt‑dlp), STT/LLM calls.
- Local Dev Tips:
  - Install: `pip install -e .[dev]` and optional deps (`pypandoc`, `docling`, `yara`, `python-magic`, `puremagic`). Ensure `ffmpeg`, `yt-dlp`, optional `tesseract` are on PATH.
  - Start API: `python -m uvicorn tldw_Server_API.app.main:app --reload` (docs at /docs). Use `X-API-KEY` or JWT depending on `AUTH_MODE`.
  - Quick curls: see “Related Endpoints” and try `process-*` routes for ephemeral processing.
- Pitfalls & Gotchas:
  - Large archives: enforce nesting/uncompressed limits to avoid zip bombs; prefer ephemeral temp dirs.
  - OCR/Docling are optional; guard imports and provide fallbacks with clear warnings.
  - Never accept client API keys; select provider/model from server config only.
  - Chunk overlap must be < size; enforced by chunker validators.
- Follow-up candidates:
  - Consolidate duplicate parsing paths; unify analysis prompt profiles.
  - Expand email/PST parsing; add more robust HTML sanitization policies.
  - Improve adapter coverage for additional VLMs and OCR engines.

References
- `Docs/Code_Documentation/Ingestion_Media_Processing.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_PDF.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_Documents.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_Audio.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_Video.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_Ebooks.md`
- `Docs/Code_Documentation/Ingestion_Pipeline_MediaWiki.md`

Example Library Usage
```python
# PDF (bytes → dict)
from pathlib import Path
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import process_pdf
data = Path('sample.pdf').read_bytes()
res = process_pdf(data, filename='sample.pdf', parser='pymupdf4llm', perform_chunking=True)
print(res['status'], len(res.get('chunks') or []))

# Documents (path → dict)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext.Plaintext_Files import process_document_content
res = process_document_content(Path('sample.txt'), True, {'method':'recursive','max_size':1000,'overlap':200}, False, False, None, None, None, None)
print(res['status'], res['metadata'])

# Audio (batch)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Files import process_audio_files
res = process_audio_files(inputs=['sample.mp3'], transcription_model='base.en', transcription_language='en', perform_analysis=False, perform_chunking=True)
print(res['processed_count'])

# Video (YouTube URL)
import tempfile
from tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib import process_videos
tmp = tempfile.mkdtemp(prefix='vid_')
out = process_videos(
    inputs=['https://www.youtube.com/watch?v=dQw4w9WgXcQ'],
    start_time=None,
    end_time=None,
    diarize=False,
    vad_use=False,
    transcription_model='small',
    transcription_language='en',
    perform_analysis=False,
    custom_prompt=None,
    system_prompt=None,
    perform_chunking=True,
    chunk_method='sentences',
    max_chunk_size=1000,
    chunk_overlap=200,
    use_adaptive_chunking=False,
    use_multi_level_chunking=False,
    chunk_language='en',
    summarize_recursively=False,
    api_name=None,
    use_cookies=False,
    cookies=None,
    timestamp_option=False,
    perform_confabulation_check=False,
    temp_dir=tmp,
)
print(out['processed_count'])
```
