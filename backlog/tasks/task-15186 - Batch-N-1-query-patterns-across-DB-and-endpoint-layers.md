---
id: TASK-15186
title: Batch N+1 query patterns across DB and endpoint layers
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 3. Plan: Docs/Plans/2026-10-06-perf-batch-3-n-plus-one-batching-implementation-plan.md. Citations metadata map (ChaChaNotes_DB.py:25594); conversation settings IN-batch (character_chat_sessions.py:7327); message-count COUNT fallback (:7299); prompt keyword enrichment batch (Prompts_DB.py:2380); watchlist source tags batch incl. limit=10000 callers (Watchlists_DB.py:2212, endpoints/watchlists.py:2258); notes export IN query; kanban group counts; RAG-context metadata map (message_store.py:2025); collections tag resolve batch; media keyword write batch; sharing and vector-store gathers; writing export; bulk prompt keyword existence check; clustering projection + batched writes (conversation_enrichment.py:317); search_conversations limit params; get_all_content limit guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-13515 to TASK-15186 on 2026-10-31 (TASK-13960): TASK-13515 now names only "Preserve pooled SQLite handles across Media DB migrations" (backlog/tasks/task-13515 - Preserve-pooled-SQLite-handles-across-Media-DB-migrations.md). Before 2026-10-31 both tasks used TASK-13515; Docs/Development/Backlog_Task_Id_Renumbering.md lists every renumbered id.
W4 Stage 4 (webui-perf batch 4, TASK-13524) consolidated [BE] request note — client-side mitigations landed on branch codex/webui-perf-w4-http-arch; server endpoints requested from backend perf batch 3: (1) batch POST /api/v1/media/details/batch {ids} to replace the per-source media-details fan-out in ResearchWorkspace ChatPane ask-with-sources and StudioPane artifact generation (WP-45; client now reuses an in-memory workspace-store cache keyed by mediaId+version and fetches only misses); (2) GET /api/v1/flashcards/due-counts aggregate to replace the per-deck due-count N+1 (WP-46; client caches per-deck counts with react-query staleTime 60s until then); (3) per-book worldbook statistics endpoint to replace the entries fetch-all behind the stats panel (WP-47; client gates the fetch-all behind the Global Statistics panel and the per-book stats tab until then); (4) KnowledgeQA rag-context whole-tail payload so retrySync can post the message+context tail in one request instead of N message writes plus M rag-context writes (WP-48; client now defers rag-context writes off the parent-chained message sequence and settles them in parallel until then).
Progress (in progress): S1+S2 complete+reviewed 595dfe8148 (citations/rag-context one map query; get_conversation_settings_for_ids; COUNT fallback); S3 complete+reviewed 09c002fb3d (fetch_keywords_for_prompts + 4 page loops batched; naive path deferred to B4 S2); S4 complete+reviewed 9218f96d+290d850 (_fetch_tags_for_source_ids insertion-order parity, get_sources_by_ids, listing caps 500/export 10000). S5: 749-line red spec staged (imports fixed, collects; 15 red, 4 fixture errors to triage), source not started. S6+S7 pending. Ledger: .superpowers/sdd/2026-10-06-perf-batch-3-n-plus-one-batching-implementation-plan/progress.md
Progress: S1-S5 complete+reviewed (see ledger). S6+S7 not started — blocked by machine disk full (99%, 129MB free). Resume instructions in .superpowers/sdd/2026-10-06-perf-batch-3-n-plus-one-batching-implementation-plan/progress.md
All 7 stages complete in worktree codex/backend-perf-remediation-20261006: S1+S2 595dfe8 (citations/rag-context one-map queries; get_conversation_settings_for_ids; COUNT fallback); S3 09c002f (fetch_keywords_for_prompts; 4 page loops; naive path deferred to B4); S4 9218f96+290d850 (_fetch_tags_for_source_ids insertion-order parity; get_sources_by_ids; caps 500 listing/10000 export); S5a e2fb8ba (get_notes_by_ids exports; links SQL pagination; kanban grouped counts; get_board dead-branch fix); S5b c2224c0 (tag resolve multi-VALUES both DBs; _resolve_keywords_batched with restore/FTS/link parity + ON CONFLICT link fix; prompts bulk id-IN+JOIN); S7 4e86d86+5199fcf (clustering projection + chunked UPDATEs; search limit/offset/projection; content-dump guard; PG LIMIT ALL); S6 66d61cf (stats gather+semaphore; owner gathers; get_workspaces_by_ids; get_writing_sessions_by_ids). Reviews: 7 dispatched, all Approved, 0 unresolved findings; bandit 0 across all touched paths. Stage tests: 8+5+12+24+3+3 new. Pre-existing xdist cross-file flake documented (16-18 failures with AND without changes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 3 landed: every audited N+1 pattern in the DB and endpoint layers is batched — citations/rag-context/settings/keywords/tags/notes/kanban/media-keyword writes all use single IN queries (or single multi-VALUES writes); watchlist listings capped with bulk exports preserved; endpoint gathers concurrent; clustering writes batched; two pre-existing bugs fixed along the way (get_board lists branch; restored-keyword UNIQUE link failure).
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
