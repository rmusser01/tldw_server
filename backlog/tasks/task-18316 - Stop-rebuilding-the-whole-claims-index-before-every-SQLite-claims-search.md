---
id: TASK-18316
title: Stop rebuilding the whole claims index before every SQLite claims search
status: Done
labels:
- claims
- database
- sqlite
- performance
dependencies:
- TASK-18272
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
search_claims runs FTS5 'rebuild' before every SQLite search. That rewrites the whole claims index inside a write transaction for each read, makes searches wait for the writer slot, and indexes deleted claims again. The claims_ai, claims_au and claims_ad triggers already keep the index current, and TASK-18272 repairs indexes earlier versions damaged. Remove the rebuild, let search use a read transaction, and keep search working when the index is missing or damaged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A SQLite claims search does not write to the database and works while another connection holds the write lock
- [x] #2 Search finds active claims and never returns deleted ones, using the index the triggers maintain
- [x] #3 Search still finds claims when claims_fts is missing or damaged, and reopening the database refills an index that was missing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Removes redundant work and uses the existing read_transaction; it sets no new rule.
Why the rebuild existed: it came in with commit 52d4403b192 (2025-10-21) for databases whose triggers might not have been installed yet, such as fresh test databases. ensure_sqlite_fts now installs the triggers on every verified open.
Trigger coverage: all Claims writes are plain INSERT, UPDATE or DELETE plus the foreign-key cascade from Media. A test covers insert, text change, soft delete, restore and cascade, then runs FTS5's integrity check.
Index failures: search now matches the claim text when the index query fails, in a transaction of its own, because a corrupt index page also fails the end of the first one. Invalid FTS5 syntax takes the same path; it used to return nothing. ensure_sqlite_fts also refills an index table that is missing while its triggers are still there.
Known limit: the old rebuild also healed a damaged index on the next search. That now needs POST /api/v1/claims/rebuild_fts, which cannot repair a corrupt file page. Damage that raises no error can hide older claims until then.
Review (Opus): two important findings fixed (rows lost when a corrupt page failed the transaction end; the damaged-index test did not reach the new code) and one minor (warning wording). Re-review found nothing blocking.
Verification (Python 3.12, SQLite 3.50.4): 4 tests failed before the change and 1 more before the review fix. Claims suite on the first commit: 1782 passed, 3 failed on an overloaded machine; the 3 pass alone. Media DB, RAG and Workflows files: 1671 passed, 5 failed; the same 5 fail with the same errors on base 24d8977232e. Claim-search files with PostgreSQL required: 38 passed. 20,000 claims: search about 2 ms, the removed rebuild about 330 ms. ruff and mypy ratchets, suppression guard and Bandit passed.
Not run: the full test suite and a live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
SQLite claims search no longer rebuilds the whole index first. It only reads, so it does not wait for writers, and it falls back to matching the claim text when the index is missing or damaged. A missing index is refilled on the next open.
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
