---
id: TASK-15181
title: Draft backend performance remediation program plans 2026-10-06
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Umbrella planning task. Index: Docs/Plans/2026-10-06-perf-remediation-coordination-index.md. Drafts staged implementation plans (Batches 0-7) for the 2026-10-06 backend efficiency review (~45 confirmed findings) and creates stage tasks TASK-13512-13519. Backend-only (tldw_Server_API/**); WebUI/apps/** out of scope (separate workstream).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-13511 to TASK-15181 on 2026-10-31 (TASK-13960): TASK-13511 now names only "Diagnose and repair offline Email integration CI tripwire failure" (backlog/tasks/task-13511 - Diagnose-and-repair-offline-Email-integration-CI-tripwire-failure.md). Before 2026-10-31 both tasks used TASK-13511; Docs/Development/Backlog_Task_Id_Renumbering.md lists every renumbered id.
Integration onto dev (0e78a26dcb), branch codex/perf-remediation-integration. This program's tasks TASK-13511/13513/13515 were renumbered on dev to TASK-15181/15185/15186; TASK-13512/13514/13516-13519 kept their IDs. Re-ported because dev moved the code after the fork: the B2 template compile cache and identity short-circuit now live in app/core/Utils/template_render.py; the B1 ChaCha fixes (default-character ensure once per cached instance, 60s health-probe TTL via CHACHA_HEALTH_PROBE_TTL_SECS, INFO log demoted) now live in core/Character_Chat/chacha_db_provider.py and core/DB_Management/chacha/runtime.py. Superseded by dev and removed: the Collections/Watchlists tag-id batchers and the Media keyword filter (dev's shared tag_identity and filter_clauses match by identity and keep display casing). Dropped because dev changed the behaviour: conversation delete now trashes only the conversation row (CS-N2, #3104), so soft_delete_all_messages_for_conversation had no caller and was removed with its tests.
Defects found while integrating, all fixed with a regression test: the LLM reranker batch prompt used an undefined name, so every rerank of two or more passages raised NameError (TASK-13519); the bulk prompt keyword update treated a trashed prompt as existing and relied on a DB guard, and its query was raw SQL in an endpoint (now PromptsDatabase.fetch_existing_prompt_ids); Watchlists _fetch_tags_for_source_ids ordered by st.rowid, which PostgreSQL lacks; the prompt listing search matched the raw prompt_definition_json instead of dev's authored-snapshot rule. Dev's ratchets are all green. Settled by change: raw SQL moved to the DB layer, one shared RAG import in legacy_maintenance, six oversized functions split (chat_service build_context_and_messages, ChromaDBManager.process_and_store_content, MediaDBRetriever._retrieve_vector, unified_rag_pipeline, run_audio_jobs_worker, run_chatbooks_core_jobs_worker), three tests now patch collaborators where they live. Ceilings raised with reasons: global statements (config.py 6 to 7, database_retrievers.py +2); endpoint monkeypatch watchlists.py 45 to 46; function parameters (chat_service executors +1 and +2, _recover_expired_processing_jobs +1); CharactersRAGDB surface (methods +2, delegated +5, private reaches +5). Locked in or regenerated: scope-predicate baseline (8 line moves), keyword identity listing.py 2 to 0, function-size entry moved to config:_build_and_log_configs.
For the owner to confirm: prompt search now returns an empty page on a zero-match FTS search instead of falling back to a substring scan, so a partial-word search no longer matches. Verified pre-existing on dev at 0e78a26dcb, not from this merge: test_list_collections_empty_endpoint is order-dependent under pytest-randomly; test_a_stream_dropped_before_any_output_is_refunded_and_writes_no_row hangs in this environment; seven task IDs are each held by two files.
Integration onto dev@1a3fce33f0 complete on codex/perf-remediation-integration:
- Sweep-C deterministic fixes (9) and batch-B regression fixes (5) verified on Python 3.12.
- Flagged decisions for owner review: (1) prompt search returns empty page on zero-match FTS instead of substring fallback; (2) chat-history FTS optimization dropped in favor of dev's single substring LIKE contract; (3) dedup switched to exact candidate index (shingle inverted index + SimHash bands); (4) workflows scheduler signature diffing dropped in favor of dev's _register_cron_job; (5) get_all_content_from_database signature change reverted.
- All 609 tests/lint ratchets pass; Bandit clean (0 new findings); 8 new perf env vars documented in Docs/Operations/Env_Vars.md.
PR #4043 in-depth code review remediation (2026-12-02): restored media/ingest_jobs.py from origin/dev keeping only _collect_jobs_for_batch missing_batch_group=True; fixed HTML sanitizer rel=noopener noreferrer filter in Upload_Sink; closed _moderation_resend_boundary bypasses and refreshed _estimated_request_tokens after saved-media injection; fixed WorldBookService cross-instance invalidation/locking; fixed PostgreSQL crashes/RLS/UTC bugs in Jobs/manager.py (psycopg3 conn.transaction + max_inflight), ChaCha conversation/message/keyword stores, media_db search_keywords/legacy_maintenance/keywords_repository, Collections_DB, Kanban_DB (>900 chunking), Watchlists_DB (last_success_at + scope limits); switched Prompts_DB FTS5 search to token-level prefix matching + Unicode LIKE UDF; fixed AsyncOpenAIProvider array batching, SemanticCache miss fallback/zero-norm, LLMReranker batch handling, removed stateful _RERANKER_REGISTRY leak/race, fixed ChromaDB dedup IEEE-754 ceil, MediaWiki per-import ChromaDBManager/progress, MCP protocol ContextVar RBAC batching/Prometheus bounds/JWT naive-datetime lock, config.py refresh generation/env signature/deepcopy, Utils.safe_read_file BOM/priority, api_key_manager cache deque leak, Workflows/core_jobs_worker backoff/locking, and watchlist_alert_rules_db LRU connection cache. Verified: targeted domain suites + MCP/Quick Ingest/Prompts/Chat/Jobs/Workflows/RAG/Embeddings/WebScraping passing, Bandit 0 new findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
