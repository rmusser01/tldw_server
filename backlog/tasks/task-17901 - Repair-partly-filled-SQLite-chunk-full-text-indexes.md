---
id: TASK-17901
title: Repair partly filled SQLite chunk full-text indexes
status: In Progress
labels:
- media-db
- search
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev, _needs_rebuild in tldw_Server_API/app/core/DB_Management/media_db/runtime/chunk_fts_ops.py treats the SQLite chunk index as healthy once one live chunk is indexed. A store whose index was filled before its write-through triggers were installed can miss chunks written in between, and is never repaired, so chunk text search silently misses them. Compare the live chunks with the indexed documents and rebuild once when any are missing, without a full scan on every start of a large database.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A SQLite media database with several live chunks of which only some are indexed is repaired once when it is opened again
- [x] #2 A database whose triggers were already installed over a partly filled index is repaired as well
- [x] #3 Start-up cost on a large healthy database is measured and stays small
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/020-db-management-per-user-paths-and-content-backend.md already keeps SQLite bootstrap in Media DB, and the index model, triggers and retrieval contracts are unchanged. Only the one-time completeness check is new.
Reproduced on dev: a store with Alpha, Beta and Gamma chunks and only Alpha indexed still matched only Alpha after reopening, both without triggers and with the triggers dev had already installed over the gap.
Schema setup runs again whenever the database file changed, not only at process start, so comparing every chunk each time was rejected. Measured on 100,000 healthy chunks: later starts 0.06 ms median, the same as dev; the one-time comparison 18 ms wall, 16 ms CPU.
Opus review twice, no Critical findings. Fixed: the later-starts test was skipped by the schema verification cache and proved nothing; a failed repair inside a caller transaction could leave the marker over a gap; the docs now say the comparison checks for an entry, not matching text.
Known limit: text edited in place while no update trigger existed keeps its old index entry. No Media DB code path edits chunk text in place.
Verification: chunk index, media database, retrieval and PostgreSQL suites, 1656 passed and 7 failed. Six failures also occur with the helper from dev and their test files are changed in open PRs 5976 and 5788. The seventh is a Hypothesis input-speed check on a function without a database; it failed on an overloaded Mac and passed alone. Bandit and ruff are clean on the touched code. The full repository suite was not run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The first setup of a SQLite Media DB compares every live chunk with the indexed documents, rebuilds once if any are missing, and records the check as a comment in the insert trigger, in the same transaction. Later setups keep the constant-time probe. ensure_chunk_fts() always compares every chunk.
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
