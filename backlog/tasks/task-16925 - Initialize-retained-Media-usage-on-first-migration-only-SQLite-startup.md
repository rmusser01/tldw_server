---
id: TASK-16925
title: Initialize retained Media usage on first migration-only SQLite startup
status: Done
labels:
- sync
- storage
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A fresh file-backed AuthNZ store without packaged SQL migrates users after the quota field check. Native retained uploads then lose the original before it can sync.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A first SQLite pool opening with migration-only schema has a zero initialized retained byte counter and preserves it on reopen.
- [x] #2 A paired server retains an uploaded original and Chatbook reads its exact bytes in both directions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Preserve existing retained-original accounting on file-backed SQLite bootstrap. No new schema contract or policy.
1. Reproduce with the real SQLite pool.
2. Ensure the users table exists before applying retained-byte accounting.
3. Verify fresh bootstrap, reopen, packaged startup and paired exchange.
On a new file database without sqlite_users.sql, run the existing AuthNZ migrations before acquiring the upgrade lock so the retained-byte upgrade can see users. Keep the in-memory schema requirement and strict validation. The regression reproduced a missing retained_media_bytes column, then verified a 22-byte charge survives reopening.
Verification with Python 3.12: python -m pytest -q tldw_Server_API/tests/AuthNZ/unit/test_database_pool_sqlite_memory.py tldw_Server_API/tests/AuthNZ/integration/test_media_original_quota.py -k 'not test_db_pool' (19 passed, 9 PostgreSQL variants deselected). python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev --jobs 0 passed, including Bandit and 117 static checks. Chatbook test_automatic_files_in_both_directions passed against both the packaged SQLite schema and the original migration-only runtime from d926f130a7. Temporary loopback libraries only.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fresh SQLite homes using file migrations now retain uploaded Media originals on the first start. Verified exact two-way file transfers and persisted quota accounting. No API, quota policy or deployment changes.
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
