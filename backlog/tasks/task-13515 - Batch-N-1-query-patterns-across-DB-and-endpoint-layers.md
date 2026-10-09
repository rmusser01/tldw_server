---
id: TASK-13515
title: Batch N+1 query patterns across DB and endpoint layers
status: To Do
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
Progress (in progress): S1+S2 complete+reviewed 595dfe8148 (citations/rag-context one map query; get_conversation_settings_for_ids; COUNT fallback); S3 complete+reviewed 09c002fb3d (fetch_keywords_for_prompts + 4 page loops batched; naive path deferred to B4 S2); S4 complete+reviewed 9218f96d+290d850 (_fetch_tags_for_source_ids insertion-order parity, get_sources_by_ids, listing caps 500/export 10000). S5: 749-line red spec staged (imports fixed, collects; 15 red, 4 fixture errors to triage), source not started. S6+S7 pending. Ledger: .superpowers/sdd/2026-10-06-perf-batch-3-n-plus-one-batching-implementation-plan/progress.md
Progress: S1-S5 complete+reviewed (see ledger). S6+S7 not started — blocked by machine disk full (99%, 129MB free). Resume instructions in .superpowers/sdd/2026-10-06-perf-batch-3-n-plus-one-batching-implementation-plan/progress.md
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
