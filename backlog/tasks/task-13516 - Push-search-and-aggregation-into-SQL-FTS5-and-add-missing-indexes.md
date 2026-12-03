---
id: TASK-13516
title: Push search and aggregation into SQL/FTS5 and add missing indexes
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 4. Plan: Docs/Plans/2026-10-06-perf-batch-4-sql-fts-pushdown-implementation-plan.md. Chat-history retriever FTS5 MATCH (chacha/chat_history_queries.py:41); remove or bound prompts naive fallback (Prompts_DB.py:2672); chat analytics SQL GROUP BY (endpoints/chat.py:7781); keyword autocomplete LIKE+LIMIT (media/listing.py:234); moodboard FTS (ChaChaNotes_DB.py:34271); skill registry prefix match (:26338); drop LOWER() in media keyword subquery (media_search_repository.py:291); conversations(client_id,last_modified) index on both backends + schema version bump (coordinate TASK-13403); jobs metrics single GROUP BY; audio worker owner-strict single query; drop ingest_jobs full-scan fallback (media/ingest_jobs.py:478).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All 8 stages complete in worktree codex/backend-perf-remediation-20261006: S1 8192559+ad72830 (chat-history retriever FTS5/to_tsquery + warning-level LIKE fallback); S2-S4 9f9a9b0 (naive fallback bounded, analytics GROUP BY with verified timezone parity, bounded autocomplete); S5+S6 506974e+5cf398d (moodboard notes_fts/tsvector both backends after review caught PG regression; media keyword filters un-LOWERed on NOCASE index; skill-registry deliberately unchanged); S7 no-op — client_id composite indexes already upstream on both backends (pinned by test); S8 f0f4dc8+4135e8e (reconcile one-aggregate both backends; audio owner counts one IN-aggregate; batch fallback deleted). Reviews: all Approved, 2 fix rounds verified (PG moodboard branch; dead-code deletion). Stage tests 4+10+5+2; regressions incl. 819-passed moodboard/media and 128-passed Jobs selections; bandit 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 4 landed: every audited scan path now uses its index — chat-history evidence and moodboard rules match via FTS, analytics buckets in SQL, keyword lookups are LIMIT-bounded and index-usable, jobs metrics/owner-selection aggregate in one query. One audit finding (conversations client_id index) proved already fixed upstream.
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
