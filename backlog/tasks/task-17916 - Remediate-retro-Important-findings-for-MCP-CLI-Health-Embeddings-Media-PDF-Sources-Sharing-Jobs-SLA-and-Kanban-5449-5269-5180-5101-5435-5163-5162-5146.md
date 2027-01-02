---
id: TASK-17916
title: 'Remediate retro Important findings for MCP CLI/Health, Embeddings, Media PDF/Sources,
  Sharing, Jobs SLA, and Kanban (#5449 #5269 #5180 #5101 #5435 #5163 #5162 #5146)'
status: Done
labels:
- retro-review
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive code-review Important findings across 8 zero-conflict PRs (#5449, #5269, #5180, #5101, #5435, #5163, #5162, #5146). ADR required: no (targeted bug fixes, concurrency/connection hardening, and SQL parity within existing architectures).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5449: Convert cyclic symlink RuntimeError to ELOOP OSError and harden/test fchown & 0o444 guards in MCP gateway CLI export
- [x] #2 PR #5269: Include CharactersRAGDBError/PromptsDatabaseError/SQLiteError in MCP content health probe exception tuples
- [x] #3 PR #5180: Normalize Google provider checks in Notes semantic embeddings, cap outer batch size by adapter max_batch_size, and enforce monotonic deadline across chunks
- [x] #4 PR #5101: Resolve imported_media/ PDF originals, remove masking exists() check with bounded streaming reads, and normalize Storage backend init errors
- [x] #5 PR #5435: Scope shared_source_media_ids to mutated candidate_ids with malformed-JSON guard, pass touch_existing=False when shared, and raise typed IngestionSourceUrlOccupiedError
- [x] #6 PR #5163: Enter media_db.worker_connection_scope() in _build_recipient_source_preview and isolate per-owner ChaCha operations in shared_with_me
- [x] #7 PR #5162: Order SQLite SLA breach candidates chronologically by UTC with NULLS LAST and wrap PostgreSQL SET LOCAL cursor in _pg_transaction
- [x] #8 PR #5146: Add single-snapshot Kanban board/list DAL reads and enforce parent board/list archive/delete filters plus include_deleted in get_card_counts_for_list_ids
- [x] #9 Targeted pytest, ruff, mypy, Bandit, static_lint_suite, suppression guard, and pre-push review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Neon review fixes: fixed 6 existing Media/Kanban tests for get_size/retrieve_stream and list_lists_with_counts, removed unused MagicMock (ruff F401), cleared TQT tautology_suspect with returned row/param assertions, applied default monotonic deadline in GoogleEmbeddingsAdapter.aembed and recomputed retry deadline in _post_embedding, closed BytesIO on stream exceptions in media_pdf_original, and added regression tests for Google deadlines, sharing worker_connection_scope, WorkspaceStore archived bool, shared media_sink touch_existing, and Kanban archived parent counts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all live retro Important findings across 8 PRs (#5449, #5269, #5180, #5101, #5435, #5163, #5162, #5146) with pytest, ruff, mypy, Bandit, static_lint_suite, suppression guard, and ratchets passing.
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
