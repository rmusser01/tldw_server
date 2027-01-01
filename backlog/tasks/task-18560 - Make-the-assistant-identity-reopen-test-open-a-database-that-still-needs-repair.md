---
id: TASK-18560
title: Make the assistant identity reopen test open a database that still needs repair
status: In Progress
labels:
- tests
- chacha
- sqlite
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six SQLite cases of test_reopen_repairs_compare_normalized_binding fail on dev. The test damages a conversation in a file whose completed-repair marker is current, then expects reopening to repair it. Since af242fb0111 (TASK-15721.1449) a marked file skips compatibility repairs, so the row stays as written. Decide whether the skip or the test is wrong and correct that side.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is confirmed at af242fb0111 and its parent
- [x] #2 Every current conversation writer and a restored older backup are checked for unrepaired rows in a marked file
- [x] #3 All cases of test_conversation_assistant_startup.py pass on SQLite and PostgreSQL with the same row assertions
- [x] #4 test_chacha_sqlite_reopen.py still passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the same six SQLite cases pass at af242fb0111^ (6 passed) and fail at af242fb0111 (6 failed); that commit does not change the test file. The marker chacha_sqlite_repairs_v1 is published only after a complete maintenance pass, which includes repair_conversation_assistant_identity. The test damaged a row after that point by direct SQL.
Decision: the skip is intended and the test was out of date. add_conversation, update_conversation and upsert_conversation_from_sync all normalize identity, so a stored character_id always gets kind character and a numeric assistant_id. Chat, Chatbook and OpenWebUI imports and native forks create rows through add_conversation; the other UPDATE statements on conversations do not blank these fields. A probe of 864 combinations through the write paths stored 416 and rejected 448, with no unrepaired row in the marked file.
Restored backups: an older backup without the marker, restored over a marked file with the product restore function, was repaired on the next open.
Change: the test now also removes the marker, which is the state older releases left. Its row assertions are unchanged. A new test checks on both backends that the local, update and Sync writers fill missing Character fields, because the skip depends on it.
ADR required: no. This is a test correction; the repair marker contract in DB_Management/README.md is unchanged.
Verification on Python 3.12 with PostgreSQL 18: test_conversation_assistant_startup.py passed 45 SQLite and 50 PostgreSQL cases, no skips; test_chacha_sqlite_reopen.py passed 11. run_local_ci.py --fast --no-pytest passed (compileall, ruff and mypy ratchets, repo guards); Bandit skipped because only a test file changed. An independent review found no product fault; its two wording corrections are applied.
Update 2027-01-01: PR #5956 (TASK-16988) merged the same marker deletion into dev on 2026-12-31. dev was merged into this branch and its version of that line kept. This task now adds only test_local_and_sync_writers_fill_missing_character_identity, which guards the condition that makes the repair skip safe.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The reopen test damaged a row in a SQLite file whose repairs were already recorded as complete, a state that current writers and restored backups do not produce. The test correction itself reached dev through PR #5956 (TASK-16988). What remains here is a new test, on SQLite and PostgreSQL, that local and Sync writes fill missing Character identity, which the repair skip relies on. No product code changed. In Progress until merged.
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
