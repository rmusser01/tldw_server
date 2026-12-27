---
id: TASK-18043
title: 'Remediate retro Important findings for RAG Retrievers, MediaModule, Chatbooks,
  and NoteStore (#4952 #5128 #5144 #5206 #5215)'
status: Done
labels:
- retro-review
- bugfix
- rag
- mcp
- chatbooks
- notes
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate all remaining retroactive code-review Important findings for merged PRs #4952, #5128, #5144, #5206, and #5215 (final 5 of 142 Important findings).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #4952 & #5144: MediaDBRetriever closes/acloses owned vector_store even when _own_media_db=False; ClaimsService and MediaModule release PGVectorAdapter pools cleanly on close/eviction/shutdown
- [x] #2 PR #5128: Bound allowed_note_ids/include_note_ids queries without SQLite connection leaks per batch; preserve best rank/payload in _reciprocal_rank_fusion on duplicate doc IDs; keep multi-batch error handling consistent
- [x] #3 PR #5144: MediaModule keys PostgreSQL cache scope via backend_target_key for cross-context invalidation, treats vector_store=None as 5s negative cooldown without caching degraded/error results, builds/closes retrievers outside _user_db_cache_lock, and initializes cache/lock attributes safely in __init__
- [x] #4 PR #5206: Preserve item-level skipped_items and accurate total/processed/partial-failure counters across queued Chatbooks worker and sync HTTP endpoint
- [x] #5 PR #5215: Add partial title indexes on notes and conversations (PG & SQLite), use self._owner_filter() in NoteStore.find_live_title, normalize whitespace in _import_notes before conflict lookup, and serialize per-owner rename conflict-check + insert
- [x] #6 Regression tests and mechanical gates (pytest, ruff, mypy, Bandit, static_lint_suite, suppression guard, ratchets) pass with zero regressions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — localized bugfixes for retriever/vector-store lifecycle cleanup, SQLite batch safety, RRF deduplication, MediaModule cache scope/cooldown/locking, Chatbooks import item counts & per-owner lock, and ChaCha title index/owner-scope fixes with no architectural change.
Pre-push review (2dbde3e5) findings resolved: preserved 2-arg _execute_query mock compatibility in NotesDBRetriever._retrieve_allowed_notes + short-circuiting _normalize_allowed_note_ids; held strong references in _PENDING_CLOSE_TASKS and closed _drain coro on RuntimeError in MediaDBRetriever._close_vector_store_sync; guarded MultiDatabaseRetriever.aclose with inspect.iscoroutinefunction; incremented item counters in finalize_account_restore and reconciled worker_result with ImportJob in jobs_worker; fixed NoteStore.find_live_title PG deleted=FALSE under OwnerScope.NOT_APPLICABLE; matched SQLite deleted=0 in ConversationStore.recent_chats_with_title (verified via EXPLAIN QUERY PLAN); ensured PG partial title indexes on existing v71+ schemas in _postgres_schema_is_current/_finalize_schema_postgres and removed redundant v9->v10 PG note index; offloaded _is_user_db_evicted and added shutdown/cooldown guards in MediaModule. Re-verified: 55/55 pytest (including test_knowledge_qa_live_regressions, test_retrieval_cutoffs, test_media_semantic_cache, test_chatbooks_worldbook_roundtrip, test_rag_retrievers_media_chatbooks_notes_retro_fixes), ruff 0 new, mypy 0 new, Bandit 0 new, suppression guard pass, ceilings pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive Important findings for #4952, #5128, #5144, #5206, and #5215. Verified: pytest (74 passed / 43 PG-skipped across retro fixes, media semantic cache, chatbooks worldbook roundtrip, and conversation conflicts; 31 passed on re-run), ruff diff-ratchet (0 new), mypy diff-ratchet (0 new), Bandit (0 new HIGH/MED), static_lint_suite (117/117), suppression guard (pass), and function-size/monkeypatch ratchets (0 hits on touched files).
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
