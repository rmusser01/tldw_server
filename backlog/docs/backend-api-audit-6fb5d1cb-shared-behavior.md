---
id: DOC-3
title: Shared backend functions and contract comparisons
---

Tracking task TASK-15721, commit `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. The [source manifest](backend-api-audit-6fb5d1cb-manifest.md) maps each file number to its full path.

## Contract decisions

- Offset pagination in `tldw_Server_API/app/api/v1/utils/pagination.py:12–37` returns a typed model. With a known total the default compares offset plus count against total. With an unknown total it infers another page from a full count unless the caller supplies an explicit lookahead decision. A missing count normalizes to zero. With more results, the returned offset advances by the requested limit. VN policy and script lists use a known-total, limit-based rule and expose legacy aliases. Their consolidation needs to preserve that rule on short pages. See TASK-15721.2.
- Email search in `tldw_Server_API/app/api/v1/endpoints/email.py:221–239` serializes the shared model and adds total_pages. Embedding job listing in `media_embeddings.py:1030–1048` uses a lookahead and an unknown total. Workflow listing in `workflows.py:2268–2271` suppresses an offset when using a cursor. Scheduled automation in `tldw_Server_API/app/services/scheduled_task_automation_service.py:251,364,514` advances by the number delivered. Forcing limit-based stepping on that code would change short-page behavior. Each of these differences affects clients.
- `tldw_Server_API/app/api/v1/utils/http_errors.py:205–281` maps input, conflict, and database errors, and can supply sanitized public detail. The notes-graph route uses this mapping. The notes-task route's separate handler includes backend exception text. The notes-task finding gives the exception and status compatibility matrix.
- For applications that need media existence or type alone, `tldw_Server_API/app/core/DB_Management/media_db/repositories/media_lookup_repository.py:80–106` selects status metadata and applies the active-row filter. The full by_id read at lines 46–67 includes document content. Content consumers need that wider result. Reader-specific task records identify the narrow callers.
- Timestamp handling depends on failure policy. `tldw_Server_API/app/api/v1/utils/datetime_utils.py:21–46` falls back to the current clock and preserves a supplied datetime's timezone state. A time-range filter must compare actual instants and handle malformed bounds deliberately. Interchanging the parsers changes which notes pass a range.
- Generic Jobs ownership/idempotency, storage containment, and version-selection findings have shared repair owners. The coverage ledger maps independent caller evidence back to those IDs. A structural duplicate is a search lead until consumers, defaults, exceptions, side effects and dependency direction have been compared.

## Findings across module boundaries

The audited commit is `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. Paths below are relative to `tldw_Server_API/app/`. Test paths are relative to `tldw_Server_API/tests/`. Finding references identify canonical records in the audit ledger. The manifest and coverage ledger give whole-file coverage. DOC-3 lists the 727 directly imported utility declarations. Static importer counts describe which files depend on a helper. They do not measure call frequency.

### Examples that cross module boundaries

- **Require a recoverable server copy before clients delete their originals.** In [TASK-15721.3055](../tasks/task-15721.3055%20-%20Require-recoverable-workspace-data-before-authorizing-legacy-deletion.md), the API accepts client digest/count receipts at `api/v1/endpoints/workspace_migrations.py:220–281`. `core/DB_Management/ChaChaNotes_DB.py:18367–18426,18573–18605` compares those receipts against the same client’s declarations and marks legacy deletion eligible. The existing `Workspaces/test_workspace_migration_api.py:186–245` grants permission to delete both legacy chunks after two receipts and zero uploaded payload bytes. Gate that permission on an independent durable readback. Include previously finalized receipt-only sessions.

- **Bind the authenticated owner at persistence and retrieval.** For [TASK-15721.1006](../tasks/task-15721.1006%20-%20Scope-Jobs-idempotency-to-its-owner-on-SQLite-and-PostgreSQL.md), Jobs uniqueness and its conflict lookup omit owner identity on SQLite and PostgreSQL. Media ingestion and embedding root/stage submissions depend on the winning job. At `core/Jobs/manager.py:create_job:1294–1326,1555–1594`, fix the uniqueness key and recovery lookup together, migrate existing rows, and preserve system-job deduplication. Test two owners using the same domain/type/key, plus same-owner retry. For [TASK-15721.2556](../tasks/task-15721.2556%20-%20Propagate-the-recipe-owner-into-live-RAG-vector-retrieval.md), per-user SQLite handles are already selected but the vector retriever substitutes owner 0. Trace `core/Evaluations/recipes/rag_answer_quality_execution.py:419–433`, `api/v1/endpoints/rag_unified.py:648–733,2049–2097` and `api/v1/endpoints/slides.py:2222–2242` to `core/RAG/rag_service/unified_pipeline.py:2308–2347`. Verify vector collection selection with disjoint user corpora and shared model settings. The path-derived cache key can distinguish the SQL stores while the independently selected vector collection is wrong.

- **Make admission and accounting survive concurrency, retries and cancellation.** [TASK-15721.2727](../tasks/task-15721.2727%20-%20Reserve-daily-transcription-minutes-atomically-before-accepting-concurrent-work.md) covers HTTP transcription and WebSocket audio. The HTTP handler checks usage before inference and charges after it at `api/v1/endpoints/audio/audio_transcriptions.py:833–866,1087–1095`. The ledger operation ID at `core/Usage/audio_quota.py:727–736` also treats unrelated chunks of equal duration as one charge. Two independent 90-second charges in a disposable SQLite ledger retained **90 seconds total**. Reserve per owner/day before expensive work, settle using a stable per-operation key, and release on failure. For [TASK-15721.1106](../tasks/task-15721.1106%20-%20Reserve-ACP-session-capacity-before-provisioning-a-runner-session.md), `api/v1/endpoints/agent_client_protocol.py:2599–2644` and `agent_orchestration.py:1826–1855,1955–1971` check before remote provisioning. Reserve each primary and reviewer slot and compensate failed registrations. File-generated and retained-original quota records share this accounting principle but belong to different business writes, with different replacement, retention and error behavior.

- **Recover complete user data on reads and reconnects.** [TASK-15721.1452](../tasks/task-15721.1452%20-%20Read-every-citation-from-conversation-metadata-without-hydrating-chat-messages.md) silently drops later citations. [TASK-15721.2955](../tasks/task-15721.2955%20-%20Replay-retained-ACP-history-across-the-live-subscriber-queue-bound.md) drops events inside its advertised replay window. Both have small deterministic regressions below. After these, prioritize [TASK-15721.1180](../tasks/task-15721.1180%20-%20Read-native-Chroma-embedding-matrices-consistently-in-startup-claims-and-vector-copy.md) across startup, claims clustering and vector copying. A native-shaped 1×3 NumPy result with declared dimension 4 produced an OK strict startup. Claims and copy perform the same invalid matrix truth test in `core/Claims_Extraction/claims_clustering.py:104–113` and `core/RAG/rag_service/vector_stores/chromadb_adapter.py:298–330`. A shared presence check should retain the native array. Startup still validates dimension, clustering still validates row/ID alignment, and copying still converts for its destination. Cover empty, one-row, multi-row and legacy list results.

- **Remove synchronous work paid by ordinary reads.** [TASK-15721.1529](../tasks/task-15721.1529%20-%20Remove-full-admin-state-reads-and-exclusive-locks-from-principal-resolution.md) affects routes using `api/v1/API_Deps/auth_deps.py:get_auth_principal:1332–1385`. [TASK-15721.1449](../tasks/task-15721.1449%20-%20Run-ChaChaNotes-repair-migrations-once-for-current-SQLite-databases.md) affects reopening current user databases. Fixtures below show recurring bytes and database work independent of the result requested. Reach and frequency put these ahead of narrow list optimizations.

## Workloads and verification targets

| Finding | Observed workload at the pin | Regression target |
|---|---|---|
| [TASK-15721.1529](../tasks/task-15721.1529%20-%20Remove-full-admin-state-reads-and-exclusive-locks-from-principal-resolution.md) | **Measured.** With 1,024 synthetic incident descriptions of 1 KiB each, three unchanged reads each consumed 1,070,095 bytes. The request loop can poll for an exclusive file lock for up to five seconds by default. See `services/admin_system_ops_service.py:57–109,218–242,380–382`. | A small maintenance-state read has cost independent of incident/history bytes. Preserve cross-worker visibility of changes, allowlists and admin bypass. |
| [TASK-15721.1449](../tasks/task-15721.1449%20-%20Run-ChaChaNotes-repair-migrations-once-for-current-SQLite-databases.md) | **Measured.** A second construction of a current SQLite DB containing eight cards generated 685 trace callbacks, including two flashcard FTS table drops, three rebuild commands and 49 trigger drops plus 49 creations. See `core/DB_Management/ChaChaNotes_DB.py:5975–5981,11796–11870,11975–12020`. | Current healthy schema reopens without those repairs. Exercise an old schema and explicit repair separately. Existing `Services/test_startup_chacha_warmup.py` covers scheduling. |
| [TASK-15721.1452](../tasks/task-15721.1452%20-%20Read-every-citation-from-conversation-metadata-without-hydrating-chat-messages.md) | **Measured.** With one citation on message 1,001, the public bibliography returned zero citations after 5,002 SQLite SELECT trace callbacks. `api/v1/endpoints/chat.py:6362–6384` calls `core/DB_Management/ChaChaNotes_DB.py:15071–15111`, which hydrates the earliest 1,000 messages. | Scan the narrow citation fields in bounded pages with no attachment or per-message reads. Include message 1,001; retain deduplication, message associations, first-cited order and error signaling. Ordinary message pages needing attachments have a separate batched-read fix, [TASK-15721.1354](../tasks/task-15721.1354%20-%20Batch-image-and-RAG-metadata-reads-for-conversation-pages.md). |
| [TASK-15721.1270](../tasks/task-15721.1270%20-%20Build-indexed-predicates-for-selective-scheduled-task-lists.md) | **Measured.** Counting one rare family among 2,500 same-owner definitions used 15,095 SQLite VM callbacks versus 30 with the same data and existing owner/family index using directly bound predicates. See `core/DB_Management/Scheduled_Tasks_DB.py:910–985,1128–1195,1360–1424`. | Compare plan and VM work for selective and unfiltered requests, preserving count and order. This comparison required no new index. |
| [TASK-15721.1075](../tasks/task-15721.1075%20-%20Fetch-latest-source-metadata-only-for-the-requested-media-page.md) | **Measured query plan.** A one-ID, one-row page against 2,000 synthetic document versions materialized the latest-metadata relation and scanned its index before seeking the requested media row. See `core/DB_Management/media_db/repositories/media_search_repository.py:52–67,552–559,609–617`. | Limit eligible media IDs first where compatible with the filter and order. Compare latest fields against `MediaDB2/test_read_contract_sqlite.py:113–156`. Keep full content for consumers that require it. |
| [TASK-15721.2955](../tasks/task-15721.2955%20-%20Replay-retained-ACP-history-across-the-live-subscriber-queue-bound.md) | **Measured.** All 1,500 sequential events fit in a 10,000-item retention ring. A new subscriber got exactly 1,000. The first overflow was at 1,001 on an idle consumer. SSE and multiplex use `core/Agent_Client_Protocol/event_bus.py:20–31,64–102,120–133`. | Page retained events against a cursor and hand off to live delivery without gaps. Preserve inclusive sequence, heartbeat, queue limit and explicit handling of expired history. |
| [TASK-15721.1](../tasks/task-15721.1%20-%20Page-VN-generation-history-in-the-database-before-decoding-revisions.md) | **Code-derived count.** For G generations and R revisions, `core/VN_Play/service.py:2128–2218` performs G+1 data queries plus fixed checks, transfers G+R rows and sorts R revisions before returning 25 by default, at most 100. | Use a scoped count and ordered page. A 20-row page decodes at most 20 revisions with a constant number of data queries. An exact count or deep offset can still scan index keys. |
| [TASK-15721.3390](../tasks/task-15721.3390%20-%20Batch-keyword-association-reads-for-prompt-lists-search-pages-and-formatted-exports.md) | **Code-derived count.** With default keyword export, 500 selected prompts add 500 membership queries through `api/v1/endpoints/prompts.py:636–644` and `core/DB_Management/Prompts_DB.py:2199,2687–2698`. | Use bounded batches of selected IDs and preserve prompt order, keyword order, empty memberships and the opt-out. |

VM callbacks, trace statements, file bytes and event counts measure different resources. They do not establish production latency or a portable speedup.

## Reuse decisions and intentional differences

- **Pagination.** `api/v1/utils/pagination.py:12–37` produces typed metadata. Known total uses offset plus the number returned by default. Unknown total uses a full-page inference unless the caller supplies lookahead. Missing count normalizes to zero. If there is another page, the default next offset advances by the requested limit. VN policy/script lists use a limit-based known-total rule and legacy aliases; short pages can differentiate their result. Email adds total pages (`api/v1/endpoints/email.py:221–239`), embeddings uses explicit lookahead with unknown total (`media_embeddings.py:1030–1048`), workflow cursor mode suppresses the offset (`workflows.py:2268–2271`), and scheduled automation advances by the delivered count (`services/scheduled_task_automation_service.py:251,364,514`). Verify empty, short, full-final and beyond-final pages, unknown totals and cursor mode when consolidating.
- **Provider errors.** Bedrock, Groq, Mistral and Qwen have four identical executable `normalize_error` bodies at `core/LLM_Calls/providers/{bedrock_adapter.py:566–607,groq_adapter.py:194–238,mistral_adapter.py:175–215,qwen_adapter.py:261–301}`. Their eight chat/stream call sites can use a shared envelope/status implementation. Preserve provider identity, exception type, fallback text, 400 diagnostics and generic non-HTTP delegation. DeepSeek and Google interpret additional fields differently. Native Anthropic Messages passthrough bypasses the OpenAI compatibility converter. Test the four target adapters with fixtures through `LLM_Adapters/unit/test_error_normalization.py`.
- **Ownership and durability.** Notes REST and Web Clipper need the same stable note-ID-to-attachment-directory mapping ([TASK-15721.3047](../tasks/task-15721.3047%20-%20Use-one-collision-resistant-attachment-directory-key-for-Notes-and-Web-Clipper.md)), with old UUID directories still readable. VN and Persona visual package exporters need staging ownership through checksum, validation and handoff ([TASK-15721.3218](../tasks/task-15721.3218%20-%20Remove-failed-persona-visual-export-artifacts-after-final-verification.md)); each package keeps its own archive rules. Shared A/B vector storage needs owner-scoped references through the last release ([TASK-15721.2419](../tasks/task-15721.2419%20-%20Release-reused-A-B-embeddings-after-their-last-reference-disappears.md)), including legacy metadata returned as JSON text or a native PostgreSQL mapping.
- **Error, time and worker contracts.** `api/v1/utils/http_errors.py:205–281` supports sanitized input/conflict/storage mappings for Notes. Preserve public status/detail contracts when sharing it. `api/v1/utils/datetime_utils.py:21–46` may substitute the current clock on parsing failure; a range filter must define invalid-bound behavior. Jobs WorkerSDK has user-facing lease/admission semantics; Scheduler owns dependency ordering and registered handlers. Likewise, an authorized admin backup listing intentionally spans shared schedules while mutation checks scope. See `Docs/Plans/2026-03-10-admin-ui-backup-scheduling-authoritative-design.md:47–56,155–183` relative to repository root.

## Unfiled leads and the checks that could settle them

These entries retain uncertainties with a plausible effect on callers. They are excluded from verified-finding totals.

| Lead at the pinned commit | Specific check |
|---|---|
| `core/Jobs/event_stream.py:119–125,165–169` clears nested row-security scope after its write fallback. | Trace a supported PostgreSQL caller past a failed dedicated write. Determine whether the same connection performs another owner-scoped read before scope is reapplied. |
| `core/Billing/subscription_service.py:657,735,787,816` and `core/AuthNZ/repos/billing_repo.py:319–360,481–503` acquire again during a Stripe customer lookup. | Confirm an optional deployed integration calls this webhook dispatcher on a one-slot pool. The shipped OSS profile retired the Stripe schema and has no such dispatcher caller. |
| `core/Persona/memory_integration.py:568,737` resumes a mutable source by offsets; `core/Persona/live_control.py:28` holds stream presence in-process. | Establish whether migration permits concurrent source mutation or requires a frozen source; if concurrent, compare resumed IDs with a frozen reference. Establish whether active presence is promised across worker processes before a two-worker visibility test. |
| `core/Persona/visual_portability/provider_archive_retrieval.py:45,125,264,400` reuses a deterministic staging path. `visual_portability/exporter.py:230–231,281,302,370` labels export provenance mode. | Find a supported consumer of the materializer and check whether an ordinary failed retry removes a completed local archive. For provenance, compare the format specification with full/redacted output on the same fixture. `core/Persona/visuals.py:531–555` also needs an authoring contract for duplicate trigger IDs and numeric booleans. |
| `core/Chat/chat_history.py:212` caps replacement cleanup at 10,000 old messages. `core/Chat/chat_exceptions.py:381` supplies a context handler with broad suppression. | Identify a supported caller for each compatibility interface; on a private history compare the old tail after replacement, and verify how a caller observes an unexpected exception. |
| `core/DB_Management/PromptStudioDatabase.py:2685,6211,7091`; `core/Jobs/manager.py:3809,3891,3981`; `core/Scheduler/services/dependency_service.py:181`; `core/Scheduler/backends/sqlite_backend.py:629`. | Confirm a runtime consumer of private cumulative lease renewal, batch Jobs transitions, topological ordering or SQLite dead-letter recovery before assigning runtime impact. Do the same for test-wired Scheduler buffer and worker shutdown at `core/Scheduler/core/async_write_buffer.py:416` and `improved_worker_pool.py:451,663`. |
| `core/Prompt_Management/prompt_studio/bootstrap_manager.py:15`, `prompt_executor.py:165` and `core/Prompt_Management/Prompts_Interop.py:336`. | Identify external adoption of these library APIs. Verify advertised DB engines for bootstrap SQL, effective batch size versus eagerly created coroutines, and actual use of the OO export/search surface before treating these as REST costs. |
| `api/v1/schemas/media_request_models.py:62–72` accepts keywords at media PUT; `api/v1/endpoints/media/item.py:406,538` also exposes an explicit keyword mutation. | Check existing client requests and public contract for keyword-only PUT, comparing persisted tags with the dedicated endpoint. |
| `core/Chatbooks/chatbook_format_v1_1.py:90,328–336` compares checksum text; `core/Chatbooks/exceptions.py:422` converts jitter to integer. | Confirm permitted digest casing with an independent supported producer. Find a runtime retry caller and a subsecond-retry requirement before changing delay behavior. |
| `core/Evaluations/metrics.py:175–194` and `core/Embeddings/metrics_integration.py:53–56` reuse cache metric names. | Exercise the supported import orders in a clean registry and compare actual labels after the embedding helper registers. For `api/v1/endpoints/personalization.py:69`, confirm whether any active producer passes non-session resource IDs before interpreting session_count as inaccurate. |

Additional compatibility leads have no established mounted consumer. In `core/Moderation/semantic_matcher.py:43` and `governance_io.py:83`, check for supported callers passing embedding arguments or requesting replacement imports. Check whether any supported caller selects zero trailing characters in `core/security_utils.py:10` or registers `core/Logging/json_log_formatter.py:15,46` as a Loguru callback. For the exported prompt-generation helper at `core/Prompt_Management/Prompt_Engineering.py:72,657`, verify a dependent caller needs repeated named placeholders to resolve independently. The active logging path uses native Loguru serialization.

The last two character routes add a recovery-policy lead. `api/v1/endpoints/character_chat_sessions.py:6624–6669,6696–6756` tombstones child messages on chat deletion, then restores only the parent via `core/DB_Management/chacha/conversation_store.py:1219–1226`. Confirm whether restoring a chat should restore exactly the child messages removed by that deletion and how to distinguish separately deleted messages before filing a restoration contract. The verified direct-mode partial deletion has its own task, [TASK-15721.4106](../tasks/task-15721.4106%20-%20Make-direct-mode-chat-soft-deletion-and-message-tombstones-atomic.md).

## Validation boundaries

The pinned pagination, API utility and router-registration selection passed 239 tests. The focused ACP event bus, SSE consumer, templates and policy checks passed 75. The final character route review added 24 helper tests and five focused route/compatibility tests, all passing. Separate ChaCha dependency, Messages and Sandbox HTTP selections passed 41, nine and 28 tests respectively. These suites overlap in dependencies and do not measure repository-wide coverage. An earlier run of that same selection had 12 router failures and 227 passes. Its failures included a router wrapper without a path attribute. The later pinned run passed all 239. SQLite, source-backed query plans, local files, native-shaped library results and safe in-process fixtures support the measurements above. PostgreSQL command contracts, SQL, migrations and deployment wiring were inspected with source and selected driver fixtures. No live PostgreSQL, remote model, hosted provider, customer database or production workload benchmark was used for these claims.

## Final Chat, Persona and Chatbook checks

On the pinned Chat tree route, an instrumented store supplied 1,200 children and the response returned 199. An analytics request read 1,200 conversations to return one bucket. A public shared-conversation response with a normal PNG failed its Pydantic serialization. The Chat continuation helper fetched 100 complete ancestor records, including image reads, to return a two-message window. The corresponding tasks identify which callers need attachment contents and which only need to verify ownership.

The character summary fixture supplied 50 messages. The summarizer marked 40 compressed after representing 24. The exemplar fallback counted 200 of 250 candidate IDs and returned no rows at offset 200. A Chatbook backup of a character with a two-byte portrait omitted that character from its manifest. A reversed 500-message OpenWebUI chain required 125,250 parent checks. These figures come from disposable fixtures. The final checks passed 41 Chat endpoint tests, 29 character-related tests, two Chat service tests, and four Persona/Chatbook selections.

## Directly imported utilities

The table lists declarations in the four initial search areas for which a production module has a direct, top-level first-party import at this commit. References within functions, dynamic imports and method dispatch may add callers. Caller counts are counts of distinct importing files. They do not measure runtime frequency. The code search also compared complete function bodies across the backend, ignoring the function's own name and its docstring.

### API utilities

| Declaration (manifest ID and line) | Importing files | Example manifest IDs |
|---|---:|---|
| `resolve_page_pagination_metadata` (202 line 133) | 2 | 378, 379 |
| `cache_response` (605 line 205) | 3 | 331, 333, 340 |
| `generate_etag` (605 line 165) | 3 | 338, 339, 429 |
| `get_cache_client` (605 line 70) | 1 | 333 |
| `get_cached_response` (605 line 238) | 3 | 331, 333, 340 |
| `is_not_modified` (605 line 198) | 3 | 338, 339, 429 |
| `coerce_datetime` (606 line 21) | 1 | 265 |
| `parse_timed_effects` (606 line 50) | 1 | 265 |
| `build_deprecation_headers` (607 line 11) | 4 | 256, 260, 328, 429 |
| `client_disconnect_handler` (608 line 80) | 1 | 2530 |
| `global_unhandled_exception_handler` (608 line 48) | 1 | 2530 |
| `map_db_error_to_http` (609 line 145) | 52 | 169, 170, 171, 172 |
| `build_cursor_pagination_meta` (610 line 40) | 3 | 202, 279, 290 |
| `build_offset_pagination_meta` (610 line 12) | 10 | 202, 374, 405, 934 |
| `build_page_pagination_meta` (610 line 57) | 11 | 202, 260, 274, 292 |
| `prototype_error_responses` (612 line 67) | 1 | 385 |
| `prototype_http_error` (612 line 72) | 2 | 385, 405 |
| `delete_media_vectors` (613 line 26) | 1 | 338 |
| `invalidate_rag_caches` (613 line 75) | 4 | 338, 352, 355, 1237 |

### API dependencies

| Declaration (manifest ID and line) | Importing files | Example manifest IDs |
|---|---:|---|
| `get_audit_service_for_user` (167 line 876) | 7 | 255, 264, 270, 286 |
| `get_or_create_audit_service_for_user_id` (167 line 830) | 3 | 256, 368, 369 |
| `get_or_create_audit_service_for_user_id_optional` (167 line 847) | 6 | 428, 1220, 1250, 2536 |
| `get_chacha_db_for_owner` (168 line 808) | 1 | 301 |
| `get_chacha_db_for_user` (168 line 766) | 35 | 240, 248, 260, 261 |
| `get_chacha_db_for_user_id` (168 line 742) | 10 | 242, 248, 264, 410 |
| `resolve_chacha_user_base_dir` (168 line 331) | 1 | 363 |
| `get_collections_db_for_user` (169 line 15) | 15 | 254, 276, 281, 300 |
| `try_get_collections_db_for_user` (169 line 43) | 1 | 335 |
| `_resolve_media_db_for_user` (170 line 250) | 1 | 248 |
| `get_media_db_for_owner` (170 line 287) | 1 | 2741 |
| `get_media_db_for_user` (170 line 266) | 46 | 245, 247, 254, 272 |
| `try_get_media_db_for_user` (170 line 418) | 6 | 251, 271, 339, 440 |
| `get_meetings_db_for_user` (171 line 18) | 1 | 357 |
| `get_meetings_db_for_websocket` (171 line 91) | 1 | 357 |
| `get_prompts_db_for_user` (172 line 267) | 2 | 384, 388 |
| `try_get_prompts_db_for_user` (172 line 416) | 2 | 444, 446 |
| `get_slides_db_for_user` (173 line 41) | 1 | 410 |
| `get_watchlists_db_for_user` (174 line 14) | 3 | 274, 275, 439 |
| `try_get_watchlists_db_for_user` (174 line 48) | 2 | 444, 446 |
| `try_get_workflows_db_for_user` (175 line 39) | 2 | 444, 446 |
| `check_auth_rate_limit` (177 line 1881) | 1 | 256 |
| `check_rate_limit` (177 line 1865) | 35 | 208, 212, 216, 218 |
| `get_auth_principal` (177 line 1332) | 64 | 179, 192, 208, 209 |
| `get_current_active_user` (177 line 1565) | 1 | 256 |
| `get_db_transaction` (177 line 377) | 24 | 209, 210, 222, 224 |
| `get_jwt_service_dep` (177 line 553) | 1 | 256 |
| `get_org_policy_from_principal` (177 line 1619) | 1 | 279 |
| `get_password_service_dep` (177 line 548) | 4 | 229, 236, 256, 429 |
| `get_rate_limiter_dep` (177 line 714) | 8 | 256, 258, 288, 363 |
| `get_registration_service_dep` (177 line 720) | 4 | 236, 256, 298, 369 |
| `get_session_manager_dep` (177 line 558) | 4 | 224, 229, 256, 429 |
| `get_storage_service_dep` (177 line 725) | 1 | 429 |
| `rbac_rate_limit` (177 line 1991) | 39 | 264, 270, 276, 281 |
| `require_api_key_scope` (177 line 1417) | 1 | 429 |
| `guard_backpressure_and_quota` (178 line 157) | 3 | 336, 347, 372 |
| `LimitEnforcer` (179 line 398) | 1 | 264 |
| `get_billing_org_id` (179 line 145) | 2 | 250, 264 |
| `propagate_billing_headers` (179 line 36) | 6 | 342, 343, 344, 345 |
| `require_within_limit` (179 line 188) | 14 | 250, 264, 286, 325 |
| `resolve_org_id_for_principal` (179 line 168) | 1 | 248 |
| `get_document_generator_service` (180 line 6) | 1 | 266 |
| `get_chat_workflows_db` (181 line 162) | 1 | 269 |
| `get_chat_workflows_user` (181 line 107) | 1 | 269 |
| `get_federation_provisioning_service_dep` (182 line 46) | 2 | 216, 256 |
| `get_identity_provider_repo_dep` (182 line 36) | 2 | 216, 256 |
| `get_oidc_federation_service_dep` (182 line 41) | 2 | 216, 256 |
| `require_enterprise_federation` (182 line 27) | 2 | 216, 256 |
| `chunking_contract_kwargs` (183 line 70) | 2 | 188, 191 |
| `get_guardian_db_for_user` (184 line 20) | 3 | 298, 302, 402 |
| `get_guardian_db_for_user_id` (184 line 15) | 2 | 298, 302 |
| `get_job_manager` (185 line 49) | 8 | 270, 276, 284, 301 |
| `try_get_job_manager` (185 line 63) | 2 | 440, 446 |
| `get_kanban_db_for_user` (186 line 266) | 9 | 310, 311, 312, 313 |
| `handle_kanban_db_error` (186 line 338) | 6 | 311, 312, 313, 314 |
| `kanban_rate_limit` (186 line 514) | 9 | 310, 311, 312, 313 |
| `get_request_routing_decision_store` (187 line 15) | 2 | 260, 264 |
| `get_add_media_form` (188 line 55) | 2 | 325, 335 |
| `get_process_code_form` (189 line 14) | 1 | 343 |
| `get_mediawiki_form_data` (190 line 47) | 1 | 347 |
| `get_process_audios_form` (191 line 274) | 1 | 342 |
| `get_process_documents_form` (191 line 111) | 1 | 344 |
| `get_process_ebooks_form` (191 line 453) | 1 | 345 |
| `get_process_emails_form` (191 line 520) | 1 | 346 |
| `get_process_pdfs_form` (191 line 366) | 1 | 348 |
| `get_process_videos_form` (191 line 182) | 1 | 349 |
| `OrgContext` (192 line 21) | 1 | 369 |
| `_is_membership_active` (192 line 57) | 1 | 179 |
| `require_org_admin` (192 line 188) | 1 | 369 |
| `require_org_membership` (192 line 174) | 1 | 369 |
| `require_org_owner` (192 line 183) | 1 | 369 |
| `UsageEventLogger` (193 line 42) | 14 | 248, 250, 251, 264 |
| `get_personalization_db_for_user` (193 line 20) | 2 | 276, 374 |
| `get_usage_event_logger` (193 line 61) | 17 | 242, 243, 248, 250 |
| `check_rate_limit` (194 line 492) | 3 | 378, 379, 382 |
| `get_prompt_studio_db` (194 line 376) | 6 | 377, 378, 379, 380 |
| `get_prompt_studio_user` (194 line 160) | 7 | 377, 378, 379, 380 |
| `get_security_config` (194 line 469) | 4 | 378, 379, 380, 382 |
| `require_project_access` (194 line 407) | 4 | 378, 379, 380, 382 |
| `require_project_write_access` (194 line 454) | 4 | 378, 379, 380, 382 |
| `effective_setup_proxy_client_ip` (195 line 197) | 1 | 403 |
| `has_setup_proxy_headers` (195 line 241) | 1 | 403 |
| `require_local_setup_access` (195 line 347) | 1 | 403 |
| `require_shared_audio_installer_access` (195 line 87) | 1 | 403 |
| `should_trust_setup_proxy_headers` (195 line 234) | 1 | 403 |
| `guard_storage_quota` (196 line 45) | 10 | 325, 335, 342, 343 |

### Core utilities

| Declaration (manifest ID and line) | Importing files | Example manifest IDs |
|---|---:|---|
| `convert_to_seconds` (2267 line 314) | 2 | 1450, 2642 |
| `extract_text_from_segments` (2267 line 65) | 2 | 1450, 2642 |
| `generate_unique_filename` (2267 line 568) | 1 | 836 |
| `get_database_dir` (2267 line 167) | 3 | 1582, 2364, 2566 |
| `get_project_relative_path` (2267 line 187) | 2 | 987, 2546 |
| `get_project_root` (2267 line 135) | 5 | 687, 995, 1047, 1395 |
| `normalize_title` (2267 line 622) | 1 | 1332 |
| `sanitize_filename` (2267 line 653) | 8 | 281, 347, 363, 1395 |
| `verify_checksum` (2267 line 614) | 1 | 1561 |
| `get_image_processor` (2269 line 334) | 1 | 264 |
| `parse_boolean` (2270 line 6) | 4 | 260, 683, 1467, 1532 |
| `process_large_json_async` (2271 line 213) | 1 | 843 |
| `register_executor` (2272 line 17) | 2 | 1021, 2271 |
| `shutdown_executor_sync` (2272 line 87) | 1 | 2271 |
| `estimate_decoded_size` (2273 line 107) | 1 | 835 |
| `get_max_base64_bytes` (2273 line 27) | 2 | 264, 835 |
| `get_max_flashcard_asset_bytes` (2273 line 62) | 1 | 301 |
| `validate_image_url` (2273 line 209) | 1 | 264 |
| `validate_mime_type` (2273 line 94) | 1 | 2269 |
| `validate_uploaded_image_bytes` (2273 line 236) | 1 | 301 |
| `normalize_safe_metadata` (2274 line 18) | 4 | 339, 354, 1333, 1337 |
| `update_version_safe_metadata_in_transaction` (2274 line 103) | 2 | 354, 1333 |
| `resolve_path` (2275 line 8) | 1 | 1046 |
| `safe_join` (2275 line 14) | 6 | 397, 987, 1047, 1216 |
| `load_prompt` (2276 line 85) | 14 | 912, 913, 931, 940 |
| `model_dump_compat` (2277 line 17) | 21 | 244, 247, 251, 272 |
| `count_tokens` (2278 line 23) | 3 | 1219, 1235, 2095 |
| `can_import_torch_safely` (2279 line 51) | 1 | 1555 |
| `safe_import_torch` (2279 line 56) | 2 | 1555, 2170 |

### Database interfaces and helpers

| Declaration (manifest ID and line) | Importing files | Example manifest IDs |
|---|---:|---|
| `ACPSessionsDB` (981 line 290) | 2 | 204, 2534 |
| `BackendConnectionWrapper` (982 line 462) | 3 | 1034, 1036, 1039 |
| `CharactersRAGDB` (982 line 581) | 103 | 168, 240, 248, 260 |
| `CharactersRAGDBError` (982 line 256) | 56 | 168, 260, 261, 262 |
| `ConflictError` (982 line 271) | 58 | 168, 260, 262, 263 |
| `InputError` (982 line 266) | 53 | 168, 260, 261, 262 |
| `RestoreWindowExpiredError` (982 line 307) | 2 | 263, 1031 |
| `SchemaError` (982 line 261) | 3 | 168, 1031, 1706 |
| `ChatWorkflowsDatabase` (983 line 33) | 4 | 181, 269, 873, 988 |
| `CircuitBreakerOptimisticLockError` (984 line 19) | 1 | 1385 |
| `CircuitBreakerRegistryDB` (984 line 57) | 1 | 1385 |
| `CircuitBreakerStoredState` (984 line 33) | 1 | 1385 |
| `CollectionsDatabase` (985 line 483) | 35 | 169, 251, 254, 276 |
| `ContentItemNoteLinkRow` (985 line 300) | 1 | 389 |
| `ContentItemRow` (985 line 213) | 3 | 306, 389, 978 |
| `MediaCollectionItemRow` (985 line 244) | 1 | 326 |
| `MediaCollectionRow` (985 line 273) | 1 | 326 |
| `ReadingDigestScheduleRow` (985 line 308) | 1 | 2648 |
| `ReminderTaskRow` (985 line 331) | 4 | 391, 1927, 2651, 2653 |
| `SavedSearchRow` (985 line 289) | 1 | 389 |
| `UserNotificationRow` (985 line 369) | 3 | 366, 1927, 2598 |
| `ensure_connectors_tables` (986 line 64) | 1 | 1325 |
| `_sqlite_error_is_busy` (987 line 39) | 2 | 1046, 2541 |
| `create_backup` (987 line 312) | 1 | 2546 |
| `create_incremental_backup` (987 line 371) | 1 | 2546 |
| `create_postgres_backup` (987 line 564) | 1 | 2546 |
| `restore_postgres_backup` (987 line 665) | 1 | 2546 |
| `restore_single_db_backup` (987 line 443) | 1 | 2546 |
| `restore_sqlite_database_file` (987 line 129) | 2 | 1046, 2541 |
| `create_chat_workflows_database` (988 line 390) | 1 | 181 |
| `create_evaluations_database` (988 line 411) | 2 | 1279, 1317 |
| `create_prompt_studio_database` (988 line 348) | 2 | 194, 1814 |
| `create_workflows_database` (988 line 369) | 9 | 175, 303, 442, 2037 |
| `get_content_backend_instance` (988 line 215) | 14 | 170, 175, 181, 194 |
| `ingest_article_to_db` (988 line 641) | 1 | 2360 |
| `mark_media_as_processed` (988 line 678) | 4 | 352, 1237, 1462, 2635 |
| `EvaluationsDatabase` (989 line 212) | 7 | 988, 1259, 1278, 1295 |
| `GovernancePolicy` (990 line 134) | 2 | 1701, 1704 |
| `GuardianDB` (990 line 311) | 9 | 184, 298, 302, 402 |
| `SelfMonitoringRule` (990 line 154) | 1 | 1704 |
| `SupervisedPolicy` (990 line 100) | 1 | 1701 |
| `update_ingestion_source_record` (991 line 11) | 1 | 1476 |
| `ConflictError` (992 line 192) | 11 | 186, 310, 311, 312 |
| `InputError` (992 line 187) | 13 | 186, 207, 226, 310 |
| `KanbanDB` (992 line 232) | 16 | 186, 226, 310, 311 |
| `KanbanDBError` (992 line 182) | 14 | 186, 207, 226, 310 |
| `NotFoundError` (992 line 223) | 11 | 186, 310, 311, 312 |
| `_kanban_card_indexable` (992 line 129) | 1 | 1237 |
| `ManuscriptDBHelper` (993 line 120) | 1 | 449 |
| `MeetingsDatabase` (994 line 48) | 8 | 171, 357, 1676, 1677 |
| `MeetingsDatabaseError` (994 line 36) | 1 | 171 |
| `SchemaError` (994 line 40) | 1 | 171 |
| `ModerationReviewStore` (995 line 83) | 2 | 1698, 1699 |
| `iter_openwebui_chats_for_user` (996 line 173) | 1 | 882 |
| `load_openwebui_chat_file_rows_for_chats` (996 line 225) | 1 | 885 |
| `load_openwebui_file_rows_for_ids` (996 line 201) | 1 | 877 |
| `load_openwebui_folders_for_user` (996 line 188) | 1 | 882 |
| `load_openwebui_user` (996 line 156) | 1 | 882 |
| `load_openwebui_users` (996 line 143) | 1 | 882 |
| `open_validated_openwebui_db` (996 line 75) | 2 | 877, 882 |
| `validate_openwebui_file_schema` (996 line 113) | 1 | 877 |
| `CanonicalWorkspaceBridgeConflictError` (997 line 48) | 1 | 240 |
| `InvalidTransitionError` (997 line 44) | 1 | 240 |
| `OrchestrationDB` (997 line 217) | 2 | 671, 2758 |
| `OrchestrationNotFoundError` (997 line 40) | 1 | 240 |
| `PersonaVisualPortabilityRepository` (998 line 106) | 3 | 373, 1750, 1760 |
| `PersonalizationDB` (999 line 54) | 12 | 193, 276, 374, 1739 |
| `SemanticMemory` (999 line 47) | 2 | 374, 1739 |
| `UsageEvent` (999 line 37) | 2 | 193, 1739 |
| `PromptStudioDatabase` (1000 line 6948) | 14 | 194, 377, 988, 1793 |
| `_prepare_prompt_record_fields` (1000 line 179) | 1 | 380 |
| `ConflictError` (1001 line 90) | 4 | 384, 1000, 1790, 2484 |
| `DatabaseError` (1001 line 69) | 5 | 384, 1000, 1645, 1790 |
| `InputError` (1001 line 79) | 4 | 384, 1000, 1790, 2484 |
| `PromptsDatabase` (1001 line 127) | 6 | 384, 388, 1000, 1645 |
| `SchemaError` (1001 line 74) | 3 | 1000, 1790, 2484 |
| `add_or_update_prompt` (1001 line 2513) | 1 | 1790 |
| `export_prompt_keywords_to_csv` (1001 line 2553) | 1 | 1790 |
| `export_prompts_formatted` (1001 line 2638) | 1 | 1790 |
| `load_prompt_details_for_ui` (1001 line 2530) | 1 | 1790 |
| `view_prompt_keywords_markdown` (1001 line 2611) | 1 | 1790 |
| `ResearchArtifactRow` (1002 line 70) | 2 | 1929, 1953 |
| `ResearchChatLinkedRunRow` (1002 line 125) | 1 | 1953 |
| `ResearchCheckpointRow` (1002 line 57) | 1 | 1953 |
| `ResearchRunEventRow` (1002 line 85) | 2 | 1953, 1954 |
| `ResearchSessionRow` (1002 line 34) | 1 | 1953 |
| `ResearchSessionsDB` (1002 line 135) | 5 | 260, 1929, 1931, 1942 |
| `LedgerEntry` (1003 line 13) | 1 | 1960 |
| `ResourceDailyLedger` (1003 line 22) | 1 | 1960 |
| `AuditEventRow` (1005 line 80) | 1 | 2652 |
| `DefinitionRow` (1005 line 56) | 2 | 2652, 2653 |
| `PreviewRow` (1005 line 32) | 1 | 2652 |
| `ScheduledTasksDatabase` (1005 line 705) | 2 | 2652, 2653 |
| `ScheduledTasksTransaction` (1005 line 105) | 1 | 2652 |
| `SyncDatabase` (1006 line 1610) | 2 | 2143, 2158 |
| `TopicAlert` (1008 line 60) | 4 | 362, 1703, 1705, 2548 |
| `TopicMonitoringDB` (1008 line 106) | 4 | 219, 362, 1705, 2548 |
| `WatchlistRecord` (1008 line 81) | 1 | 1705 |
| `WatchlistRuleRecord` (1008 line 94) | 1 | 1705 |
| `UserDatabase` (1009 line 74) | 3 | 709, 727, 768 |
| `UserNotFoundError` (1010 line 75) | 1 | 778 |
| `UsersDB` (1010 line 88) | 2 | 778, 2548 |
| `ensure_user_directories` (1010 line 858) | 2 | 705, 717 |
| `get_users_db` (1010 line 738) | 3 | 705, 717, 780 |
| `VNAssetPacksRepository` (1011 line 264) | 7 | 2292, 2294, 2296, 2298 |
| `VNPlayRepository` (1012 line 336) | 3 | 434, 2281, 2317 |
| `BuiltinVNPolicyProfileStore` (1013 line 313) | 1 | 2321 |
| `SyncVNPolicyProfileStoreAdapter` (1013 line 899) | 1 | 2321 |
| `VNPolicyProfileStore` (1013 line 439) | 3 | 435, 436, 2321 |
| `VNProfileSnapshotRepository` (1013 line 361) | 4 | 2317, 2318, 2321, 2328 |
| `ensure_vn_profile_snapshot_tables` (1013 line 305) | 1 | 1014 |
| `VNScriptsRepository` (1014 line 120) | 4 | 2281, 2317, 2318, 2328 |
| `VoiceRegistryDB` (1015 line 77) | 1 | 2214 |
| `JobRow` (1016 line 200) | 1 | 2653 |
| `ScrapedItemRow` (1016 line 235) | 1 | 2344 |
| `SourceRow` (1016 line 162) | 2 | 2344, 2349 |
| `WatchlistContentAlertRow` (1016 line 287) | 1 | 2344 |
| `WatchlistContentAlertRuleRow` (1016 line 267) | 1 | 2344 |
| `WatchlistsDatabase` (1016 line 401) | 8 | 174, 274, 275, 439 |
| `WorkflowsDatabase` (1017 line 508) | 13 | 175, 303, 442, 446 |
| `WorkflowSchedule` (1018 line 101) | 1 | 2754 |
| `WorkflowsSchedulerDB` (1018 line 126) | 1 | 2754 |
| `count_retention_window` (1020 line 9) | 1 | 2546 |
| `AsyncDatabaseWrapper` (1021 line 33) | 1 | 1211 |
| `BackendFeatures` (1023 line 55) | 3 | 1022, 1027, 1029 |
| `BackendType` (1023 line 29) | 82 | 168, 170, 377, 442 |
| `ConnectionPool` (1023 line 296) | 3 | 1022, 1027, 1029 |
| `DatabaseBackend` (1023 line 326) | 24 | 982, 985, 987, 988 |
| `DatabaseConfig` (1023 line 75) | 18 | 709, 727, 982, 985 |
| `DatabaseError` (1023 line 19) | 47 | 169, 174, 175, 246 |
| `FTSQuery` (1023 line 278) | 3 | 1022, 1027, 1029 |
| `NotSupportedError` (1023 line 24) | 1 | 1022 |
| `QueryResult` (1023 line 237) | 12 | 982, 989, 1000, 1006 |
| `normalize_backend_name` (1023 line 44) | 1 | 1024 |
| `BackendFactory` (1024 line 381) | 1 | 1022 |
| `DatabaseBackendFactory` (1024 line 351) | 12 | 982, 985, 1006, 1009 |
| `get_backend` (1024 line 533) | 1 | 1022 |
| `is_factory_managed_backend` (1024 line 331) | 3 | 982, 985, 1138 |
| `register_backend` (1024 line 521) | 1 | 1022 |
| `release_managed_backend` (1024 line 341) | 3 | 982, 985, 1138 |
| `reset_managed_sqlite_backends` (1024 line 598) | 2 | 170, 1113 |
| `FTSQueryTranslator` (1025 line 17) | 7 | 982, 1000, 1027, 1029 |
| `ensure_chacha_rls` (1026 line 263) | 1 | 2530 |
| `ensure_prompt_studio_rls` (1026 line 251) | 1 | 2530 |
| `convert_sqlite_placeholders_to_postgres` (1028 line 39) | 1 | 1134 |
| `normalise_params` (1028 line 19) | 2 | 982, 1078 |
| `prepare_backend_many_statement` (1028 line 664) | 7 | 982, 989, 1000, 1017 |
| `prepare_backend_statement` (1028 line 633) | 10 | 982, 985, 989, 1000 |
| `replace_collate_nocase` (1028 line 208) | 1 | 1000 |
| `replace_insert_or_ignore` (1028 line 191) | 2 | 982, 1000 |
| `transform_sqlite_query_for_postgres` (1028 line 611) | 1 | 982 |
| `SQLiteBackend` (1029 line 241) | 2 | 982, 1024 |
| `ChaChaRuntimeManager` (1038 line 16) | 1 | 168 |
| `ChaChaRuntimeUnavailableError` (1038 line 12) | 1 | 168 |
| `CodeGraphRepository` (1041 line 38) | 6 | 963, 965, 968, 969 |
| `_create_optional_fts` (1041 line 1122) | 1 | 968 |
| `ContentDatabaseSettings` (1043 line 29) | 2 | 988, 1113 |
| `backend_target_key` (1043 line 157) | 3 | 985, 989, 1016 |
| `get_content_backend` (1043 line 280) | 7 | 982, 985, 989, 1016 |
| `load_content_db_settings` (1043 line 56) | 4 | 985, 1016, 1079, 1113 |
| `ConflictError` (1045 line 50) | 1 | 609 |
| `DataIntegrityError` (1045 line 64) | 1 | 609 |
| `DatabaseError` (1045 line 26) | 1 | 609 |
| `InputError` (1045 line 40) | 1 | 609 |
| `NotFoundError` (1045 line 57) | 1 | 609 |
| `SchemaError` (1045 line 33) | 1 | 609 |
| `DatabaseMigrator` (1046 line 94) | 2 | 1155, 1192 |
| `MigrationError` (1046 line 35) | 6 | 1053, 1059, 1132, 1155 |
| `DatabasePaths` (1047 line 390) | 135 | 167, 168, 170, 172 |
| `_is_test_context` (1047 line 32) | 1 | 992 |
| `_normalize_user_db_base_dir` (1047 line 95) | 1 | 2214 |
| `_resolve_user_id_for_storage` (1047 line 82) | 1 | 2143 |
| `ensure_trusted_database_parent_dir` (1047 line 258) | 1 | 990 |
| `get_user_chacha_db_path` (1047 line 883) | 3 | 1214, 1295, 1304 |
| `get_user_media_db_path` (1047 line 878) | 9 | 933, 934, 1214, 1237 |
| `normalize_output_storage_filename` (1047 line 309) | 6 | 975, 985, 1470, 1766 |
| `require_trusted_database_parent_exists` (1047 line 271) | 1 | 999 |
| `resolve_trusted_database_path` (1047 line 210) | 5 | 1008, 1015, 1212, 1276 |
| `resolve_guardian_db_for_user_id` (1048 line 44) | 2 | 184, 1701 |
| `KanbanVectorSearch` (1049 line 136) | 1 | 317 |
| `create_kanban_vector_search` (1049 line 474) | 1 | 992 |
| `is_vector_search_available` (1049 line 59) | 1 | 317 |
| `MediaWriterLike` (1051 line 51) | 1 | 372 |
| `check_media_exists` (1051 line 1044) | 2 | 354, 1425 |
| `create_media_database` (1051 line 93) | 11 | 1214, 1274, 1462, 1642 |
| `fetch_keywords_for_media` (1051 line 970) | 1 | 338 |
| `fetch_keywords_for_media_batch` (1051 line 975) | 1 | 339 |
| `get_document_version` (1051 line 1018) | 6 | 340, 354, 1214, 1333 |
| `get_full_media_details_rich` (1051 line 1000) | 2 | 338, 354 |
| `get_latest_transcription` (1051 line 1067) | 8 | 331, 333, 340, 410 |
| `get_media_by_hash` (1051 line 285) | 1 | 1333 |
| `get_media_by_id` (1051 line 153) | 8 | 338, 355, 430, 1214 |
| `get_media_repository` (1051 line 144) | 15 | 372, 392, 988, 1333 |
| `get_media_transcripts` (1051 line 1094) | 3 | 340, 1642, 2076 |
| `get_paginated_files` (1051 line 497) | 1 | 339 |
| `get_paginated_trash_files` (1051 line 526) | 1 | 339 |
| `get_unvectorized_anchor_index_for_offset` (1051 line 618) | 1 | 1642 |
| `get_unvectorized_chunk_index_by_uuid` (1051 line 653) | 1 | 1642 |
| `get_unvectorized_chunks_in_range` (1051 line 714) | 2 | 1642, 2118 |
| `has_unvectorized_chunks` (1051 line 207) | 1 | 1642 |
| `list_document_versions` (1051 line 360) | 1 | 354 |
| `lookup_section_by_heading` (1051 line 934) | 1 | 340 |
| `managed_media_database` (1051 line 111) | 29 | 392, 919, 932, 933 |
| `permanently_delete_item` (1051 line 1059) | 1 | 1642 |
| `search_media` (1051 line 339) | 6 | 306, 339, 371, 430 |
| `media_dedupe_url_candidates` (1053 line 64) | 4 | 1061, 1073, 1074, 1462 |
| `normalize_media_dedupe_url` (1053 line 39) | 2 | 1074, 1462 |
| `ConflictError` (1054 line 20) | 25 | 247, 338, 352, 354 |
| `DatabaseError` (1054 line 8) | 65 | 170, 245, 247, 281 |
| `InputError` (1054 line 16) | 45 | 247, 281, 285, 306 |
| `SchemaError` (1054 line 12) | 7 | 170, 609, 1081, 1153 |
| `create_automated_backup` (1055 line 13) | 1 | 988 |
| `fetch_keywords_for_media` (1056 line 40) | 1 | 988 |
| `get_all_content_from_database` (1056 line 23) | 1 | 988 |
| `check_media_and_whisper_model` (1059 line 124) | 1 | 988 |
| `empty_trash` (1059 line 46) | 1 | 988 |
| `permanently_delete_item` (1059 line 130) | 3 | 338, 339, 1120 |
| `get_latest_transcription` (1060 line 182) | 1 | 988 |
| `get_media_prompts` (1060 line 249) | 1 | 988 |
| `get_media_transcripts` (1060 line 157) | 1 | 988 |
| `get_specific_prompt` (1060 line 285) | 1 | 988 |
| `get_specific_transcript` (1060 line 223) | 1 | 988 |
| `check_media_exists` (1061 line 20) | 1 | 988 |
| `get_unprocessed_media` (1061 line 61) | 1 | 988 |
| `mark_media_as_processed` (1061 line 78) | 1 | 988 |
| `upsert_transcript` (1062 line 416) | 3 | 248, 1462, 2076 |
| `get_document_version` (1063 line 23) | 3 | 324, 988, 1115 |
| `import_obsidian_note_to_db` (1063 line 76) | 1 | 988 |
| `ingest_article_to_db_new` (1063 line 41) | 1 | 988 |
| `MediaDatabase` (1065 line 499) | 2 | 1064, 1066 |
| `ChunksRepository` (1068 line 11) | 2 | 1067, 1082 |
| `DocumentVersionsRepository` (1069 line 15) | 3 | 1063, 1067, 1114 |
| `DocumentWorkspaceRepository` (1070 line 36) | 4 | 329, 333, 351, 1067 |
| `KeywordsRepository` (1071 line 17) | 4 | 1056, 1067, 1114, 1126 |
| `MediaFilesRepository` (1072 line 12) | 2 | 1067, 1129 |
| `MediaLookupRepository` (1073 line 20) | 3 | 1051, 1067, 1191 |
| `MediaRepository` (1074 line 38) | 4 | 1063, 1067, 1128, 2357 |
| `MediaSearchRepository` (1075 line 71) | 2 | 1051, 1067 |
| `count_audio_presets` (1077 line 239) | 1 | 1065 |
| `create_audio_preset` (1077 line 122) | 1 | 1065 |
| `get_audio_preset` (1077 line 278) | 1 | 1065 |
| `list_audio_presets` (1077 line 190) | 1 | 1065 |
| `soft_delete_audio_preset` (1077 line 378) | 1 | 1065 |
| `update_audio_preset` (1077 line 294) | 1 | 1065 |
| `_normalise_params` (1078 line 43) | 1 | 1065 |
| `_prepare_backend_many_statement` (1078 line 28) | 1 | 1065 |
| `_prepare_backend_statement` (1078 line 14) | 1 | 1065 |
| `_resolve_backend` (1079 line 29) | 1 | 1065 |
| `_backup_non_sqlite_database` (1080 line 69) | 1 | 1065 |
| `backup_database` (1080 line 22) | 1 | 1065 |
| `_ensure_sqlite_backend` (1081 line 157) | 1 | 1065 |
| `initialize_db` (1081 line 147) | 1 | 1065 |
| `initialize_media_database` (1081 line 40) | 1 | 1065 |
| `ensure_chunk_fts` (1083 line 16) | 1 | 1065 |
| `maybe_rebuild_chunk_fts_if_empty` (1083 line 52) | 1 | 1065 |
| `add_media_chunks_in_batches` (1084 line 13) | 1 | 1065 |
| `batch_insert_chunks` (1084 line 27) | 1 | 1065 |
| `clear_unvectorized_chunks` (1084 line 40) | 1 | 1065 |
| `create_chunking_template` (1084 line 44) | 1 | 1065 |
| `delete_chunking_template` (1084 line 64) | 1 | 1065 |
| `get_chunking_template` (1084 line 80) | 1 | 1065 |
| `process_chunks` (1084 line 31) | 1 | 1065 |
| `process_unvectorized_chunks` (1084 line 96) | 1 | 1065 |
| `update_chunking_template` (1084 line 110) | 1 | 1065 |
| `cleanup_claims_analytics_exports` (1086 line 145) | 1 | 1065 |
| `count_claims_analytics_exports` (1086 line 115) | 1 | 1065 |
| `create_claims_analytics_export` (1086 line 16) | 1 | 1065 |
| `get_claims_analytics_export` (1086 line 55) | 1 | 1065 |
| `list_claims_analytics_exports` (1086 line 79) | 1 | 1065 |
| `get_claim_cluster_member_counts` (1087 line 27) | 1 | 1065 |
| `get_claim_clusters_by_ids` (1087 line 15) | 1 | 1065 |
| `update_claim_clusters_watchlist_counts` (1087 line 52) | 1 | 1065 |
| `rebuild_claim_clusters_from_assignments` (1088 line 10) | 1 | 1065 |
| `rebuild_claim_clusters_exact` (1089 line 10) | 1 | 1065 |
| `add_claim_to_cluster` (1090 line 289) | 1 | 1065 |
| `create_claim_cluster` (1090 line 250) | 1 | 1065 |
| `create_claim_cluster_link` (1090 line 127) | 1 | 1065 |
| `delete_claim_cluster_link` (1090 line 155) | 1 | 1065 |
| `get_claim_cluster` (1090 line 71) | 1 | 1065 |
| `get_claim_cluster_link` (1090 line 81) | 1 | 1065 |
| `list_claim_cluster_links` (1090 line 97) | 1 | 1065 |
| `list_claim_cluster_members` (1090 line 176) | 1 | 1065 |
| `list_claim_clusters` (1090 line 18) | 1 | 1065 |
| `rebuild_claims_fts` (1091 line 15) | 1 | 1065 |
| `list_claims` (1092 line 18) | 1 | 1065 |
| `create_claims_monitoring_alert` (1093 line 37) | 1 | 1065 |
| `delete_claims_monitoring_alert` (1093 line 180) | 1 | 1065 |
| `get_claims_monitoring_alert` (1093 line 27) | 1 | 1065 |
| `list_claims_monitoring_alerts` (1093 line 17) | 1 | 1065 |
| `update_claims_monitoring_alert` (1093 line 126) | 1 | 1065 |
| `create_claims_monitoring_config` (1094 line 38) | 1 | 1065 |
| `delete_claims_monitoring_config` (1094 line 137) | 1 | 1065 |
| `delete_claims_monitoring_configs_by_user` (1094 line 16) | 1 | 1065 |
| `get_claims_monitoring_config` (1094 line 82) | 1 | 1065 |
| `list_claims_monitoring_configs` (1094 line 24) | 1 | 1065 |
| `list_claims_monitoring_user_ids` (1094 line 145) | 1 | 1065 |
| `update_claims_monitoring_config` (1094 line 92) | 1 | 1065 |
| `get_latest_claims_monitoring_event_delivery` (1095 line 121) | 1 | 1065 |
| `insert_claims_monitoring_event` (1095 line 15) | 1 | 1065 |
| `list_claims_monitoring_events` (1095 line 42) | 1 | 1065 |
| `list_undelivered_claims_monitoring_events` (1095 line 78) | 1 | 1065 |
| `mark_claims_monitoring_events_delivered` (1095 line 106) | 1 | 1065 |
| `get_claims_monitoring_health` (1096 line 15) | 1 | 1065 |
| `upsert_claims_monitoring_health` (1096 line 25) | 1 | 1065 |
| `migrate_legacy_claims_monitoring_alerts` (1097 line 15) | 1 | 1065 |
| `get_claims_monitoring_settings` (1098 line 10) | 1 | 1065 |
| `upsert_claims_monitoring_settings` (1098 line 20) | 1 | 1065 |
| `get_claim_notification` (1099 line 59) | 1 | 1065 |
| `get_claim_notifications_by_ids` (1099 line 149) | 1 | 1065 |
| `get_latest_claim_notification` (1099 line 69) | 1 | 1065 |
| `insert_claim_notification` (1099 line 16) | 1 | 1065 |
| `list_claim_notifications` (1099 line 96) | 1 | 1065 |
| `mark_claim_notifications_delivered` (1099 line 162) | 1 | 1065 |
| `get_claim_with_media` (1100 line 44) | 1 | 1065 |
| `get_claims_by_media` (1100 line 18) | 1 | 1065 |
| `get_claims_by_uuid` (1100 line 106) | 1 | 1065 |
| `count_claims_review_extractor_metrics_daily` (1101 line 189) | 1 | 1065 |
| `get_claims_review_extractor_metrics_daily` (1101 line 16) | 1 | 1065 |
| `list_claims_review_extractor_metrics_daily` (1101 line 142) | 1 | 1065 |
| `list_claims_review_user_ids` (1101 line 224) | 1 | 1065 |
| `upsert_claims_review_extractor_metrics_daily` (1101 line 43) | 1 | 1065 |
| `list_claim_review_history` (1102 line 18) | 1 | 1065 |
| `list_review_queue` (1102 line 30) | 1 | 1065 |
| `create_claim_review_rule` (1103 line 29) | 1 | 1065 |
| `delete_claim_review_rule` (1103 line 122) | 1 | 1065 |
| `get_claim_review_rule` (1103 line 71) | 1 | 1065 |
| `list_claim_review_rules` (1103 line 10) | 1 | 1065 |
| `update_claim_review_rule` (1103 line 80) | 1 | 1065 |
| `search_claims` (1104 line 67) | 1 | 1065 |
| `soft_delete_claims_for_media` (1105 line 255) | 1 | 1065 |
| `update_claim` (1105 line 63) | 1 | 1065 |
| `update_claim_review` (1105 line 130) | 1 | 1065 |
| `upsert_claims` (1105 line 15) | 1 | 1065 |
| `load_collections_database_cls` (1106 line 8) | 4 | 1074, 1115, 1130, 1144 |
| `_dec_tx_depth` (1107 line 38) | 1 | 1065 |
| `_get_persistent_conn` (1107 line 46) | 1 | 1065 |
| `_get_tx_depth` (1107 line 24) | 1 | 1065 |
| `_get_txn_conn` (1107 line 16) | 1 | 1065 |
| `_inc_tx_depth` (1107 line 32) | 1 | 1065 |
| `_set_persistent_conn` (1107 line 52) | 1 | 1065 |
| `_set_tx_depth` (1107 line 28) | 1 | 1065 |
| `_set_txn_conn` (1107 line 20) | 1 | 1065 |
| `close_connection` (1107 line 87) | 1 | 1065 |
| `get_connection` (1107 line 68) | 1 | 1065 |
| `release_context_connection` (1107 line 94) | 1 | 1065 |
| `get_data_table_counts` (1108 line 51) | 1 | 1065 |
| `insert_data_table_columns` (1108 line 97) | 1 | 1065 |
| `insert_data_table_rows` (1108 line 195) | 1 | 1065 |
| `insert_data_table_sources` (1108 line 315) | 1 | 1065 |
| `list_data_table_columns` (1108 line 156) | 1 | 1065 |
| `list_data_table_rows` (1108 line 266) | 1 | 1065 |
| `list_data_table_sources` (1108 line 377) | 1 | 1065 |
| `soft_delete_data_table_columns` (1108 line 181) | 1 | 1065 |
| `soft_delete_data_table_rows` (1108 line 301) | 1 | 1065 |
| `soft_delete_data_table_sources` (1108 line 402) | 1 | 1065 |
| `persist_data_table_generation` (1109 line 12) | 1 | 1065 |
| `_get_data_table_owner_client_id` (1110 line 56) | 1 | 1065 |
| `_normalize_data_table_row_json` (1110 line 97) | 1 | 1065 |
| `_resolve_data_table_write_client_id` (1110 line 33) | 1 | 1065 |
| `_resolve_data_tables_owner` (1110 line 19) | 1 | 1065 |
| `_soft_delete_data_table_children` (1110 line 68) | 1 | 1065 |
| `count_data_tables` (1111 line 205) | 1 | 1065 |
| `create_data_table` (1111 line 59) | 1 | 1065 |
| `get_data_table` (1111 line 121) | 1 | 1065 |
| `get_data_table_by_uuid` (1111 line 142) | 1 | 1065 |
| `list_data_tables` (1111 line 165) | 1 | 1065 |
| `soft_delete_data_table` (1111 line 295) | 1 | 1065 |
| `update_data_table` (1111 line 232) | 1 | 1065 |
| `replace_data_table_contents` (1112 line 11) | 1 | 1065 |
| `build_media_runtime_config` (1113 line 169) | 2 | 988, 1051 |
| `create_document_version` (1114 line 16) | 1 | 1065 |
| `get_all_document_versions` (1114 line 56) | 1 | 1065 |
| `soft_delete_document_version` (1114 line 52) | 1 | 1065 |
| `soft_delete_keyword` (1114 line 48) | 1 | 1065 |
| `update_keywords_for_media` (1114 line 34) | 1 | 1065 |
| `rollback_to_version` (1115 line 38) | 1 | 1065 |
| `run_email_legacy_backfill_batch` (1116 line 20) | 1 | 1065 |
| `run_email_legacy_backfill_worker` (1116 line 280) | 1 | 1065 |
| `_resolve_email_tenant_id` (1117 line 22) | 1 | 1065 |
| `upsert_email_message_graph` (1117 line 38) | 1 | 1065 |
| `_normalize_email_label_values` (1118 line 19) | 1 | 1065 |
| `_resolve_email_message_row_for_source_message` (1118 line 39) | 1 | 1065 |
| `apply_email_label_delta` (1118 line 59) | 1 | 1065 |
| `reconcile_email_message_state` (1118 line 263) | 1 | 1065 |
| `_email_like_clause` (1119 line 178) | 1 | 1065 |
| `_parse_email_operator_query` (1119 line 94) | 1 | 1065 |
| `get_email_message_detail` (1119 line 447) | 1 | 1065 |
| `search_email_messages` (1119 line 186) | 1 | 1065 |
| `_cleanup_email_orphans_for_tenant` (1120 line 43) | 1 | 1065 |
| `enforce_email_retention_policy` (1120 line 98) | 1 | 1065 |
| `hard_delete_email_tenant_data` (1120 line 224) | 1 | 1065 |
| `_ensure_email_backfill_state_row` (1121 line 405) | 1 | 1065 |
| `_fetch_email_backfill_state_row` (1121 line 368) | 1 | 1065 |
| `_fetch_email_sync_state_row` (1121 line 50) | 1 | 1065 |
| `_resolve_email_sync_source_row_id` (1121 line 14) | 1 | 1065 |
| `_update_email_backfill_progress` (1121 line 441) | 1 | 1065 |
| `get_email_legacy_backfill_state` (1121 line 425) | 1 | 1065 |
| `get_email_sync_state` (1121 line 87) | 1 | 1065 |
| `mark_email_sync_run_failed` (1121 line 286) | 1 | 1065 |
| `mark_email_sync_run_started` (1121 line 119) | 1 | 1065 |
| `mark_email_sync_run_succeeded` (1121 line 198) | 1 | 1065 |
| `close_sqlite_ephemeral` (1122 line 9) | 2 | 1076, 1123 |
| `_execute_with_connection` (1123 line 29) | 1 | 1065 |
| `_executemany_with_connection` (1123 line 59) | 1 | 1065 |
| `_fetchall_with_connection` (1123 line 102) | 1 | 1065 |
| `_fetchone_with_connection` (1123 line 89) | 1 | 1065 |
| `execute_many` (1123 line 208) | 1 | 1065 |
| `execute_query` (1123 line 113) | 1 | 1065 |
| `MediaDbRuntimeConfig` (1124 line 31) | 3 | 1051, 1076, 1113 |
| `create_media_database` (1124 line 42) | 3 | 988, 1051, 1076 |
| `get_current_media_schema_version` (1124 line 81) | 2 | 1076, 2541 |
| `validate_postgres_content_backend` (1124 line 88) | 2 | 988, 1076 |
| `_delete_fts_keyword` (1125 line 209) | 1 | 1065 |
| `_delete_fts_media` (1125 line 125) | 1 | 1065 |
| `_update_fts_keyword` (1125 line 163) | 1 | 1065 |
| `_update_fts_media` (1125 line 19) | 1 | 1065 |
| `sync_refresh_fts_for_entity` (1125 line 247) | 1 | 1065 |
| `add_keyword` (1126 line 21) | 1 | 1065 |
| `fetch_media_for_keywords` (1126 line 25) | 1 | 1065 |
| `load_media_database_cls` (1127 line 13) | 1 | 1124 |
| `run_add_media_with_keywords` (1128 line 48) | 1 | 1065 |
| `run_search_media_db` (1128 line 13) | 1 | 1065 |
| `get_media_file` (1129 line 34) | 1 | 1065 |
| `get_media_files` (1129 line 48) | 1 | 1065 |
| `has_original_file` (1129 line 60) | 1 | 1065 |
| `insert_media_file` (1129 line 12) | 1 | 1065 |
| `soft_delete_media_file` (1129 line 64) | 1 | 1065 |
| `soft_delete_media_files_for_media` (1129 line 71) | 1 | 1065 |
| `apply_media_item_update` (1130 line 29) | 1 | 1065 |
| `get_media_visibility` (1131 line 265) | 1 | 1065 |
| `mark_as_trash` (1131 line 285) | 1 | 1065 |
| `restore_from_trash` (1131 line 332) | 1 | 1065 |
| `share_media` (1131 line 187) | 1 | 1065 |
| `soft_delete_media` (1131 line 23) | 1 | 1065 |
| `unshare_media` (1131 line 260) | 1 | 1065 |
| `fetch_all_keywords` (1133 line 146) | 1 | 1065 |
| `get_distinct_media_types` (1133 line 130) | 1 | 1065 |
| `get_media_by_hash` (1133 line 66) | 1 | 1065 |
| `get_media_by_id` (1133 line 24) | 1 | 1065 |
| `get_media_by_title` (1133 line 80) | 1 | 1065 |
| `get_media_by_url` (1133 line 52) | 1 | 1065 |
| `get_media_by_uuid` (1133 line 10) | 1 | 1065 |
| `get_media_status_by_id` (1133 line 38) | 1 | 1065 |
| `get_paginated_files` (1133 line 94) | 1 | 1065 |
| `get_paginated_media_list` (1133 line 106) | 1 | 1065 |
| `get_paginated_trash_list` (1133 line 118) | 1 | 1065 |
| `has_unvectorized_chunks` (1133 line 142) | 1 | 1065 |
| `_append_case_insensitive_like` (1134 line 20) | 1 | 1065 |
| `_convert_sqlite_placeholders_to_postgres` (1134 line 35) | 1 | 1065 |
| `_keyword_order_expression` (1134 line 13) | 1 | 1065 |
| `BackendCursorAdapter` (1135 line 54) | 2 | 1076, 1123 |
| `RowAdapter` (1135 line 10) | 1 | 1076 |
| `search_by_safe_metadata` (1136 line 19) | 1 | 1065 |
| `_resolve_scope_ids` (1137 line 15) | 1 | 1065 |
| `MediaDbFactory` (1138 line 76) | 2 | 1051, 1076 |
| `MediaDbSession` (1138 line 44) | 2 | 1051, 1076 |
| `apply_sqlite_connection_pragmas` (1139 line 26) | 1 | 1065 |
| `mark_embeddings_error` (1140 line 75) | 1 | 1065 |
| `update_media_reprocess_state` (1140 line 20) | 1 | 1065 |
| `_write_structure_index_records` (1141 line 17) | 1 | 1065 |
| `delete_document_structure_for_media` (1141 line 82) | 1 | 1065 |
| `write_document_structure_index` (1141 line 70) | 1 | 1065 |
| `delete_sync_log_entries` (1142 line 56) | 1 | 1065 |
| `delete_sync_log_entries_before` (1142 line 85) | 1 | 1065 |
| `get_sync_log_entries` (1142 line 18) | 1 | 1065 |
| `_generate_uuid` (1143 line 23) | 1 | 1065 |
| `_get_current_utc_timestamp_str` (1143 line 28) | 1 | 1065 |
| `_get_next_version` (1143 line 33) | 1 | 1065 |
| `_log_sync_event` (1143 line 72) | 1 | 1065 |
| `apply_synced_document_content_update` (1144 line 28) | 1 | 1065 |
| `list_chunking_templates` (1145 line 10) | 1 | 1065 |
| `lookup_section_by_heading` (1145 line 40) | 1 | 1065 |
| `lookup_section_for_offset` (1145 line 32) | 1 | 1065 |
| `seed_builtin_templates` (1145 line 28) | 1 | 1065 |
| `_build_tts_history_filters` (1146 line 113) | 1 | 1065 |
| `count_tts_history` (1146 line 228) | 1 | 1065 |
| `create_tts_history_entry` (1146 line 18) | 1 | 1065 |
| `get_tts_history_entry` (1146 line 267) | 1 | 1065 |
| `list_tts_history` (1146 line 170) | 1 | 1065 |
| `list_tts_history_user_ids` (1146 line 456) | 1 | 1065 |
| `mark_tts_history_artifacts_deleted_for_file_id` (1146 line 355) | 1 | 1065 |
| `mark_tts_history_artifacts_deleted_for_output` (1146 line 331) | 1 | 1065 |
| `purge_tts_history_for_user` (1146 line 406) | 1 | 1065 |
| `soft_delete_tts_history_entry` (1146 line 311) | 1 | 1065 |
| `update_tts_history_favorite` (1146 line 292) | 1 | 1065 |
| `get_unvectorized_anchor_index_for_offset` (1147 line 14) | 1 | 1065 |
| `get_unvectorized_chunk_by_index` (1147 line 22) | 1 | 1065 |
| `get_unvectorized_chunk_count` (1147 line 10) | 1 | 1065 |
| `get_unvectorized_chunk_index_by_uuid` (1147 line 18) | 1 | 1065 |
| `get_unvectorized_chunks_in_range` (1147 line 26) | 1 | 1065 |
| `MediaDbLike` (1148 line 10) | 18 | 1051, 1056, 1057, 1059 |
| `MediaDbReadLike` (1148 line 68) | 1 | 1051 |
| `is_media_database_like` (1148 line 160) | 2 | 1051, 1191 |
| `require_media_database_like` (1148 line 221) | 9 | 1056, 1057, 1059, 1060 |
| `unwrap_media_database_like` (1148 line 199) | 2 | 1051, 1191 |
| `insert_visual_document` (1149 line 44) | 1 | 1065 |
| `list_visual_documents_for_media` (1149 line 107) | 1 | 1065 |
| `soft_delete_visual_documents_for_media` (1149 line 135) | 1 | 1065 |
| `initialize_postgres_schema` (1152 line 10) | 1 | 1156 |
| `bootstrap_postgres_schema` (1153 line 68) | 1 | 1065 |
| `initialize_sqlite_schema` (1154 line 10) | 1 | 1156 |
| `bootstrap_sqlite_schema` (1155 line 166) | 1 | 1065 |
| `ensure_media_schema` (1156 line 20) | 2 | 1065, 1150 |
| `ensure_postgres_document_workspace_schema` (1157 line 159) | 1 | 1153 |
| `ensure_sqlite_document_workspace_schema` (1157 line 130) | 1 | 1155 |
| `ensure_postgres_email_schema` (1158 line 41) | 1 | 1065 |
| `ensure_sqlite_email_schema` (1158 line 21) | 1 | 1065 |
| `apply_postgres_core_media_schema` (1160 line 329) | 2 | 1065, 1153 |
| `apply_sqlite_core_media_schema` (1160 line 265) | 2 | 1065, 1155 |
| `ensure_postgres_fts` (1161 line 19) | 1 | 1153 |
| `ensure_sqlite_fts_structures` (1161 line 13) | 1 | 1155 |
| `ensure_postgres_policies` (1162 line 14) | 2 | 1153, 1179 |
| `_ensure_postgres_rls` (1163 line 37) | 1 | 1065 |
| `_postgres_policy_exists` (1163 line 19) | 1 | 1065 |
| `ensure_fts_structures` (1164 line 21) | 2 | 1065, 1161 |
| `ensure_postgres_fts` (1164 line 54) | 2 | 1065, 1161 |
| `ensure_sqlite_fts` (1164 line 34) | 1 | 1065 |
| `PostgresClaimsBody` (1166 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v10` (1166 line 15) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v17` (1166 line 22) | 2 | 1065, 1165 |
| `PostgresCollectionsBody` (1167 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v12` (1167 line 14) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v13` (1167 line 20) | 2 | 1065, 1165 |
| `PostgresDataTablesBody` (1168 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v14` (1168 line 14) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v15` (1168 line 20) | 2 | 1065, 1165 |
| `PostgresEarlySchemaBody` (1169 line 14) | 1 | 1165 |
| `run_postgres_migrate_to_v5` (1169 line 20) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v6` (1169 line 34) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v7` (1169 line 71) | 2 | 1065, 1165 |
| `run_postgres_migrate_to_v8` (1169 line 111) | 2 | 1065, 1165 |
| `PostgresEmailSchemaBody` (1170 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v22` (1170 line 14) | 2 | 1065, 1165 |
| `PostgresFTSRLSBody` (1171 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v19` (1171 line 15) | 2 | 1065, 1165 |
| `PostgresMediaFilesBody` (1172 line 29) | 1 | 1165 |
| `run_postgres_migrate_to_v11` (1172 line 38) | 2 | 1065, 1165 |
| `PostgresSequenceSyncBody` (1173 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v18` (1173 line 14) | 2 | 1065, 1165 |
| `PostgresSourceHashBody` (1174 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v16` (1174 line 14) | 2 | 1065, 1165 |
| `PostgresStructureVisualIndexBody` (1175 line 18) | 1 | 1165 |
| `run_postgres_migrate_to_v21` (1175 line 25) | 2 | 1065, 1165 |
| `PostgresTranscriptRunHistoryBody` (1176 line 22) | 1 | 1165 |
| `run_postgres_migrate_to_v23` (1176 line 29) | 2 | 1065, 1165 |
| `PostgresTTSHistoryBody` (1177 line 8) | 1 | 1165 |
| `run_postgres_migrate_to_v20` (1177 line 14) | 2 | 1065, 1165 |
| `PostgresVisibilityOwnerBody` (1178 line 19) | 1 | 1165 |
| `run_postgres_migrate_to_v9` (1178 line 25) | 2 | 1065, 1165 |
| `get_postgres_migrations` (1179 line 67) | 1 | 1065 |
| `run_postgres_migrations` (1179 line 73) | 2 | 1065, 1153 |
| `ensure_postgres_audio_presets` (1180 line 21) | 1 | 1065 |
| `ensure_postgres_claims_extensions` (1181 line 161) | 1 | 1065 |
| `ensure_postgres_claims_tables` (1181 line 39) | 1 | 1065 |
| `ensure_postgres_collections_tables` (1181 line 64) | 1 | 1065 |
| `ensure_postgres_columns` (1182 line 82) | 1 | 1065 |
| `ensure_postgres_data_tables` (1182 line 52) | 1 | 1065 |
| `ensure_postgres_data_tables_columns` (1182 line 124) | 1 | 1065 |
| `update_schema_version_postgres` (1183 line 26) | 1 | 1065 |
| `sync_postgres_sequences` (1184 line 40) | 1 | 1065 |
| `_convert_sqlite_sql_to_postgres_statements` (1185 line 9) | 1 | 1065 |
| `_transform_sqlite_statement_to_postgres` (1185 line 38) | 1 | 1065 |
| `ensure_postgres_source_hash_column` (1186 line 107) | 1 | 1065 |
| `ensure_postgres_tts_history` (1186 line 36) | 1 | 1065 |
| `ensure_sqlite_claims_extensions` (1187 line 15) | 1 | 1065 |
| `ensure_sqlite_data_tables` (1188 line 99) | 1 | 1065 |
| `ensure_sqlite_source_hash_column` (1188 line 62) | 1 | 1065 |
| `ensure_sqlite_visibility_columns` (1188 line 15) | 1 | 1065 |
| `get_db_version` (1189 line 15) | 1 | 1065 |
| `get_full_media_details` (1191 line 237) | 1 | 1190 |
| `get_full_media_details_rich` (1191 line 261) | 1 | 1190 |
| `Migration` (1194 line 16) | 1 | 728 |
| `MigrationManager` (1194 line 48) | 1 | 728 |
| `migrate_evaluations_database` (1194 line 308) | 1 | 1280 |
| `build_structured_prompt_searchable_text` (1207 line 46) | 1 | 1001 |
| `deserialize_prompt_record` (1207 line 19) | 1 | 1001 |
| `normalize_keyword` (1207 line 91) | 1 | 1001 |
| `normalize_text_for_search` (1207 line 97) | 1 | 1001 |
| `serialize_prompt_definition` (1207 line 10) | 1 | 1001 |
| `get_scope` (1208 line 88) | 13 | 170, 439, 1027, 1075 |
| `set_scope` (1208 line 57) | 2 | 177, 689 |
| `split_sql_statements` (1209 line 6) | 2 | 1009, 1027 |
| `begin_immediate_if_needed` (1210 line 90) | 8 | 982, 990, 994, 1001 |
| `configure_sqlite_connection` (1210 line 33) | 28 | 792, 980, 981, 983 |
| `configure_sqlite_connection_async` (1210 line 126) | 5 | 687, 688, 708, 2020 |
| `db_transaction` (1211 line 31) | 1 | 264 |
| `AlertRule` (1212 line 17) | 1 | 2341 |
| `create_watchlist_alert_rule` (1212 line 86) | 1 | 2341 |
| `delete_watchlist_alert_rule` (1212 line 192) | 1 | 2341 |
| `ensure_watchlist_alert_rules_table` (1212 line 52) | 1 | 2341 |
| `get_watchlist_alert_rule` (1212 line 130) | 1 | 2341 |
| `list_watchlist_alert_rules` (1212 line 58) | 1 | 2341 |
| `update_watchlist_alert_rule` (1212 line 142) | 1 | 2341 |
