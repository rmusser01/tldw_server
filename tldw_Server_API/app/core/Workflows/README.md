# Workflows

Define, run, and monitor multi‑step workflows. Includes definition/versioning, ad‑hoc and saved runs, events/artifacts, minimal engine with step adapters, and integration with the core Scheduler + recurring scheduler.

## 1. Descriptive of Current Feature Set

- Definitions & versions
  - Create/list/delete workflow definitions; create new immutable versions under a definition.
- Runs
  - Start runs from a saved definition (`run_mode` async/sync) or ad‑hoc payload; inject per‑run secrets (never persisted) and idempotency keys.
  - Ad‑hoc runs require the same `workflows` scope as saved-definition runs.
  - Events and artifacts persisted; step run entries tracked with timestamps and status.
- Step types (initial set)
  - `media_ingest`, `prompt` (templating), `llm`, `rag_search`, `kanban`, `mcp_tool`, `tts`, `webhook`, `delay`, `log`, `wait_for_human`, `wait_for_approval`, `branch`, `map`, `process_media`, `policy_check`, `rss_fetch`, `atom_fetch`, `embed`, `translate`, `stt_transcribe`, `notify`, `diff_change_detector`.
  - Map sub-steps: `map` supports nested types `prompt`, `log`, `delay`, `rag_search`, `media_ingest`, `mcp_tool`, `webhook`, `kanban` only (others are rejected).
- Scheduling
  - Recurring schedules via Workflows Scheduler (cron/APS); presence gating, concurrency mode (skip/queue), coalesce/misfire behavior, jitter.
  - Scheduler bootstrap/rescan scans all tenant rows inside each per-user scheduler DB, rather than assuming `tenant_id="default"`.
  - Manual `run-now` uses the same target resolver as recurring execution, so watchlist-backed schedules route to `watchlist_run` on the `watchlists` queue.
- Governance
  - RBAC checks on run listing and control; optional virtual keys for scheduled runs; audit events on key lifecycle operations.
  - Webhook DLQ replay and artifact GC both append workflow evidence events (`webhook_delivery` and `artifact_gc`).

### Media workflow inputs

`GET /api/v1/workflows/step-types` publishes the worker schemas for the following media steps.

- Audio processing accepts `file_uri` or ordered `files` for concatenation and mixing. Use `output_format` for the encoded container and `start_ms`, `end_ms` or `duration_ms` for time ranges. Legacy `input_path`, `input_paths`, `format` and second-based timestamps still work. Normalization defaults to -16 LUFS for catalog inputs and -23 LUFS for legacy paths. For mixing, specify one volume per file, each between 0 and 2. Concatenation applies `crossfade_ms` at each boundary. Both `ogg` and `opus` encode Ogg Opus. The worker publishes the output after FFmpeg succeeds and removes unfinished encodes on timeout, cancellation or failure.
- For video and subtitles, pass a `file_uri`, an ordered `files` list for concatenation, or `video_uri` and `subtitle_uri` for burning. Legacy `input_path`, `input_paths`, `video_path` and `subtitle_path` remain supported. Canonical fields take precedence. Video time fields ending in `_ms` are integer milliseconds. Legacy `start`, `end`, `duration` and `timestamp` accept FFmpeg seconds or time strings. Trims encode the selected frames so cuts between keyframes retain the requested range. Concatenation uses stream copy and requires compatible inputs.
- Subtitle generation writes SRT or WebVTT. Translation preserves cue timing by translating each cue's text with the selected provider and model. Set `preserve_timing` to false to pass the entire subtitle document to the translator.
- For `media_ingest`, supply one of `url`, `file_uri`, or inline `content`. Existing workflows may supply a `sources` list instead. HTTP(S) uses the tenant's download policy. Local UTF-8 text and inline content support chunking and optional persistence to the run owner's media database with `indexing.index_in_rag`. Title, author, keywords, tags and overwrite apply to those writes. Use the separate STT and embedding steps for transcription and vector generation.
- `pdf_extract` accepts `file_uri` or legacy `pdf_uri` and returns the parser's text for the entire document. Choose a PDF `parser` and set `ocr_enabled` for scanned pages. Use `document_table_extract` for structured tables. `ocr` accepts an image's `file_uri` or legacy `image_uri`. Its `engine` (legacy `backend`) must be installed and support the requested output format. File-based steps resolve inputs under the server's workflow file-access policy.

### Academic search and paper downloads

- [PubMed](https://pubmed.ncbi.nlm.nih.gov/help/) receives inclusive publication years (for example, `2020:2024`), publication types and sort order. Google Scholar forwards year bounds and date ordering to the [scholarly SDK](https://scholarly.readthedocs.io/en/stable/scholarly_user.html).
- arXiv checks UTC publication dates and accepts any selected category. Semantic Scholar checks inclusive years, case-insensitive venue and open access, including an explicit `false`. Patent search checks publication year and authority (US, EP or WO). These filters examine only the first `max_results` candidates. The filtered count covers this page. Missing evidence excludes the record.
- Invalid values return `invalid_search_filter`. Unknown options and patent classification restrictions return `unsupported_search_filter` before dispatch. The patent adapter lacks reliable classification data.
- Up to four academic SDK calls run concurrently per process. A cancelled call holds its slot until its worker exits. SDK calls have a 300-second ceiling and downloads a 60-second ceiling. A shorter step timeout takes precedence.
- Both arXiv IDs and direct paper URLs use guarded streaming. Each redirect is checked. Downloads require an identity-encoded PDF, a version header and a final EOF marker, and are limited to 50 MiB or the lower ingestion limit. These checks do not parse the full document.

Related Endpoints (file:line)
- Router (prefix `/api/v1/workflows`): tldw_Server_API/app/api/v1/endpoints/workflows.py:46
  - Create definition: 104
  - List definitions: 140
  - Create new version: 165
  - Delete definition: 201
  - Run saved: search for `@router.post("/{workflow_id}/runs"` in file (near 560+) — returns `WorkflowRunResponse`
  - Run ad‑hoc: `@router.post("/runs")` (near 620+)
  - Get run: `@router.get("/runs/{run_id}")` (near 730+)
  - List runs: `@router.get("/runs")` (near 780+)
  - Stream events: `@router.get("/runs/{run_id}/events")` (SSE/streaming; near 820+)
  - Artifacts download/export: see same file around 880+
- Scheduler (recurring): tldw_Server_API/app/api/v1/endpoints/scheduler_workflows.py:18

Related Schemas
- tldw_Server_API/app/api/v1/schemas/workflows.py:1 (definitions, runs, events)

### Calling a saved workflow

A `workflow_call` step takes the saved definition's numeric `workflow_id` as a string and an optional `inputs` mapping. The child uses the parent run's database, tenant and user. The engine pins the selected definition's version and snapshot before dispatch. Missing, inactive and inaccessible definitions return `workflow_not_found`. Recursive calls return `workflow_call_cycle`.

- With `wait: true` (the default), the parent runs the child inline and receives its `run_id`, `status`, `outputs` and `result`. A failed child fails the calling step. A cancellation or timeout while waiting cancels the child. Set `timeout_seconds` in the config to change the default 300-second wait. The enclosing step timeout still applies.
- With `wait: false`, the engine submits the child to the workflow scheduler and returns `run_id`, `status: submitted` and `async: true`. After submission the child runs independently. Use its run ID to follow its outcome.

Automatic retries of the same step run reuse the recorded child ID.

## Grading quiz answers

`quiz_evaluate` takes `questions` and an ordered `user_answers` list. A positional answer applies to the question at the same index, including when questions have string IDs. Use `{"question_id": "q2", "user_answer": "blue"}` to answer an explicit ID. An explicit ID takes precedence over a positional answer for that question. Saved workflows can still use `answers`. When both fields are present, `user_answers` wins even if it is empty. Questions can come from the preceding step, and lists can come from workflow inputs such as `{{ inputs.choices }}`.

The default `weighted` scoring awards each question's `points` (one by default) for a correct answer. `binary` gives each question one point. In `partial` mode a multi-select answer earns its fraction of correct selections among all distinct submitted and expected selections. A matching answer earns its fraction of correct pairs among all submitted and expected keys. Extra selections or keys reduce the fraction. Submit a JSON array for an array key and a JSON object for an object key. A text representation of either earns zero. Multi-select and matching questions previously saved with plain-text keys and answers still support case-insensitive comparison. Missing keys and unanswered questions earn zero. The default passing score is 70 percent.

Set `provide_feedback` to `true` for a short explanation in each result. Omitting it preserves the existing result fields. Quiz grading runs locally.

## Checking text before generation

`context_window_check` caps the prompt at `max_percentage` of the context limit (90% by default, rounded down). An explicit `reserve_tokens` can reduce this allowance further. For example, a 50% cap on 8,192 tokens allows 4,096 prompt tokens or 3,192 if the response needs 5,000 tokens. An explicit `encoding` selects a tiktoken encoding. Unrecognized model names use the existing 8,192-token fallback and tiktoken defaults to `cl100k_base` when it cannot map a model. If the tokenizer is unavailable the step estimates one token per four characters with a minimum of one for nonempty text and reports `approximate: true`.

`eval_readability` keeps the Flesch scores, `grade_level`, and `reading_ease` for stored workflows. The default metric selection includes Gunning Fog. SMOG and Fog share the local English syllable estimate. ARI counts letters and digits, and Coleman–Liau counts letters. Dale–Chall requires the optional `evaluation` extra. A missing vocabulary yields `readability_metric_unavailable` with the remaining scores intact. Set `target_grade_level` to receive `meets_target`, which is true when the displayed Flesch–Kincaid grade is at or below that target.

## Architecture Notes

### Core Flow

- Endpoint handlers validate definitions or ad-hoc payloads, persist definitions/runs through `DB_Management/Workflows_DB.py`, then either return a queued run or drive the engine for synchronous execution.
- `engine.py` is the run lifecycle owner: it loads a definition snapshot, executes registered adapters, records step runs/events/artifacts, handles pause/resume for human waits, and checks cancellation cooperatively.
- Recurring schedules live in `services/workflows_scheduler.py` and `Workflows_Scheduler_DB.py`; they resolve a target and enqueue `workflow_run` or `watchlist_run` into the core Scheduler.
- `adapters.py` is the integration boundary for Chat/LLM, RAG, media, MCP, TTS, webhook, notification, and knowledge operations. Endpoint code should not call those providers directly for workflow steps.

### State And Data

- Definitions, versions, runs, step runs, events, artifacts, idempotency keys, cancellation flags, and run metadata are workflow DB state.
- Saved and ad-hoc runs share idempotency keys within a tenant and user. Concurrent submissions with a live key return the same run ID and count once toward the daily quota. After a failed scheduler handoff, retrying with the key reuses the published run. Supply the required per-run secrets again on retry. Once the in-process scheduler acknowledges a handoff, its queue lasts for the lifetime of that process.
- Per-run secrets are held in memory by the engine and expire with the configured TTL; they are intentionally absent from persisted definition, run, and event rows.
- Events are the audit trail for operators and clients. New adapters should record enough evidence to explain side effects without storing secrets or large provider payloads.

### Security And Operations

- RBAC and token-scope checks happen at the endpoint and scheduler routes, while per-user DB scoping comes from dependency construction.
- Webhook and MCP steps cross external or tool boundaries; keep timeout, DLQ, retry, artifact, and governance behavior visible in adapter tests.
- Idempotency keys matter at both saved-run and scheduled-run boundaries. Do not mutate definition snapshots in scheduler handlers.

### Extension Checklist

- New step type: update schema validation, `_validate_definition_payload`, adapter implementation, registry capability metadata, and Workflows tests for sync and async runs.
- New schedule target: update `workflows_scheduler.py`, Scheduler handler registration, target resolver tests, and run metadata tests.
- New persisted run field: update SQLite/Postgres workflow schemas, migration tests, API schemas, and event/export behavior if clients consume it.

## 2. Technical Details of Features

- Engine & adapters
  - Minimal engine executes linear flows with pause/resume, cooperative cancel checks, and per‑run secrets cache (TTL in memory).
  - File: tldw_Server_API/app/core/Workflows/engine.py:1; adapters: tldw_Server_API/app/core/Workflows/adapters.py:1
  - Metrics integrated via `core/Metrics` where available.
- State & persistence
  - DB adapter: tldw_Server_API/app/core/DB_Management/Workflows_DB.py:1 (definitions, runs, step_runs, events, artifacts; SQLite and Postgres schemas provided).
  - Event sequence counters and partial indexes included in PG schema.
- Recurring schedules
  - Service: tldw_Server_API/app/services/workflows_scheduler.py:1; DB: tldw_Server_API/app/core/DB_Management/Workflows_Scheduler_DB.py:1
  - Endpoints: `/api/v1/scheduler/workflows` provide CRUD + dry-run + run-now.
  - Recurring schedules with `require_online` submit only after confirming an active session for the owner.
    Schedule history records `skipped_offline` after a successful lookup with no live sessions and
    `skipped_presence_unavailable` when the session store cannot be checked.
  - Presence gating, concurrency mode (skip vs queue), jitter, misfire/coalesce, next‑run persistence handled in service.
- Security & RBAC
  - Endpoint gates: claim-first dependencies (`RequirePermission(...)`) plus token scope (`TokenScopeGuard("workflows", ...)`) on scheduler routes; per‑user scoping for definitions/runs.
  - With `WORKFLOWS_MINT_VIRTUAL_KEYS` enabled, recurring saved workflow tasks carry a schedule ID. The workflow engine checks the setting again after concurrency admission and revalidates the live schedule against the owner, tenant, workflow, inputs and execution modes. A stale binding fails the run before its steps start.
  - The engine issues a per-run `workflows` token scoped to that schedule, with a lifetime set by `WORKFLOWS_VIRTUAL_KEY_TTL_MIN` (default 15). Neither Scheduler payloads nor dead-letter records receive the token. Manual runs, watchlists and ACP schedules do not request one. Existing queue records created by older releases are unaffected.
- Configuration
  - `WORKFLOWS_SCHEDULER_ENABLED`, `WORKFLOWS_SCHEDULER_TZ`, `WORKFLOWS_SCHEDULER_RESCAN_SEC`, `WORKFLOWS_SCHEDULER_DATABASE_URL`, `WORKFLOWS_SCHEDULER_SQLITE_PATH`.
  - Engine heartbeat and secrets TTL in `EngineConfig`; content backend selected via `DB_Management` helpers.
- Audit & metrics
  - API actions emit audit events; metrics counters and histograms instrument engine paths.

### Research workflow inputs

- `literature_review` uses the supplied papers in order, stopping at `max_papers` (default 20, maximum 100) or before the next excerpt would exceed the 16,000-character user prompt. This includes the topic, style instructions and ordered `sections`. Choose `narrative` (default), `systematic` or `scoping`. Existing workflows can still use `brief`, `detailed` and `comparative`.
- `paper_count` counts the papers sent to the model. Compare it with `supplied_paper_count` and `omitted_paper_count`. The `truncated` flag indicates omitted papers. Each excerpt includes up to three authors and 500 abstract characters. `abstracts_truncated` counts shortened abstracts separately. If no excerpt fits, the step returns `review_prompt_too_large` without calling the model.
- `reference_parse` accepts `reference`. Pass its `parsed` output or the `metadata` from `doi_resolve` to `bibtex_generate` as `source`, with an optional citation `key`. The generator also reads either output from the preceding step and accepts CSL publication dates and journal names. Existing `citation`, `metadata` and `cite_key` inputs remain supported.

## 3. Developer‑Related/Relevant Information for Contributors

- Folder structure
  - `core/Workflows/engine.py` — run lifecycle and execution primitives.
  - `core/Workflows/adapters.py` — integrations for step types (prompt/llm, RAG, media, webhook, MCP tools).
  - `core/Workflows/metrics.py`, `core/Workflows/registry.py` — metrics wiring and step registry.
  - `api/v1/endpoints/workflows.py` — REST endpoints for definitions/runs/events.
  - `api/v1/endpoints/scheduler_workflows.py` — recurring schedules API.
  - `services/workflows_scheduler.py` — APScheduler bridge to core Scheduler; DB: `Workflows_Scheduler_DB`.
- Patterns & tips
  - Validate definitions with `_validate_definition_payload` (size, steps count, per‑type config schema) and `_validate_dag` (targets/cycles).
  - Prefer ad‑hoc runs for experimentation; persist as definitions once stable; use idempotency keys for retries.
  - For new step types, add schema to `_validate_definition_payload`, implement adapter, register in registry, and add tests.
- Tests
  - Scheduler API/unit: tldw_Server_API/tests/Workflows/test_workflows_scheduler.py:51, 62, 85, 107, 124
  - Health/queue stats: tldw_Server_API/app/api/v1/endpoints/health.py:64, 78 (queries `WorkflowScheduler`)
  - PG advisory metrics (dual‑backend): tldw_Server_API/tests/prompt_studio/integration/test_pg_advisory_lock_stress.py:27
- Pitfalls
  - Use IANA timezones in cron; invalid expressions return 422.
  - Streaming endpoints require proper client handling (SSE); in tests some streaming paths may be skipped.
  - Secrets are in‑memory only; never persisted to DB—expect `None` after engine cleanup.
  - `stt_transcribe` uses the same STT model parsing as the audio REST API (`parse_transcription_model`), so model strings like `parakeet-mlx`, `parakeet-tdt-0.6b-v3-onnx`, `parakeet-onnx`, or `qwen2audio-*` route to the expected providers. When `language` is omitted in the step config, the adapter passes `selected_source_lang=None` to `speech_to_text`, allowing the backend to auto-detect language (consistent with `/api/v1/audio/transcriptions`).
