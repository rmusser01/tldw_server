---
id: TASK-18272
title: Stop deleting claims from the SQLite search index twice
status: Done
labels:
- claims
- database
- sqlite
- bug
dependencies:
- TASK-18265
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
soft_delete_claims_for_media sends claims_fts a second delete for every claim a media item ever had, after the claims_au trigger already removed them. FTS5 subtracts the rows twice until it reports 'database disk image is malformed'; then another media item can no longer replace its claims and stays stuck on 'Claims could not be saved.' Remove the extra delete and repair indexes earlier versions left damaged, once per database.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reprocessing two media items repeatedly on real SQLite keeps succeeding
- [x] #2 A database whose claims index was damaged by an earlier version recovers when it is next opened, and the repair does not run on later opens
- [x] #3 Claim search still finds active claims and does not return deleted ones
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Bug fix with a one-time repair; it sets no new persistence rule.
Repair design: the stored claims_au trigger text marks the repair, committed in the same transaction. No schema version change, and an older version overwrites the marker, so upgrading again repairs again. delete-all plus active claims is used because FTS5's own rebuild also indexes deleted claims. rebuild_claims_fts already worked on a damaged index.
Review (Opus): no critical or important findings. Two minor ones fixed: a physically broken claims index would have stopped the whole media database from opening, and the rollback test did not check that the write lock is released.
Verification at 8365ac9faae (Python 3.12, SQLite 3.50.4): 4 tests failed before the fix, 1 more before the review fix. DB_Management files that use Media DB, claims or FTS: more than 2300 passed, 10 failed; the same 10 fail with the same errors on base 2ff20903756. Claims suite on the first commit: 1783 passed, 6 timeouts on an overloaded machine; test_claims_cluster_vectors_existing_only passes 59 of 59 with longer time limits and the other timed-out tests each passed in a rerun. Ingestion tests that touch claims: 255 passed. Live server: the old code got an item stuck in round 3; the new code opened the same database, saved it at once and through 7 more rounds, and the index held exactly the 23 active claims. ruff and mypy ratchets, suppression guard, shard coverage and Bandit passed.
Not run: PostgreSQL tests (only a SQLite branch was removed) and the full test suite.
Seen, not changed: search_claims rebuilds the whole index on every SQLite search.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Soft-deleting claims no longer removes them from the SQLite search index a second time, so reprocessing one item cannot block another. Indexes damaged by earlier versions are rebuilt from the active claims once, when the database is next opened.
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
