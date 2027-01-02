---
id: TASK-13930
title: 'Tests: seven PostgreSQL ChaCha tests fail on dev and are tracked nowhere'
status: Done
labels:
- chacha
- postgres
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-13896/TASK-13899's review sweep, and re-run on origin/dev e06eeec68c with the same result (12 failed, 200 passed, 1 skipped across their 4 files; 5 of the 12 are TASK-13901's). Untracked: tldw_Server_API/tests/Character_Chat_NEW/unit/test_postgres_backends.py x4 (StubDB has no _verify_dictionary_schema_postgres) and tldw_Server_API/tests/DB_Management/test_character_behavior_snapshot_migration.py x3 ('CharactersRAGDB' object has no attribute '_owner_user_id'). Each sweep that touches ChaCha on PostgreSQL has to re-baseline them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The 7 tests pass on PostgreSQL, or each is fixed or removed with its reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-13950.94 verified the seven historical failures. 10e41e1dc34 supplied the owner ID and dictionary verifier previously missing in the doubles. Both complete test files now pass (63/63) after unrelated later SQL drift was repaired in TASK-13950.94.1. Additional isolated AuthNZ PostgreSQL verification passed. Bandit and Ruff passed on the changed test scope.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Historical PostgreSQL double failures cleared on dev. Follow-up fixture repair and verification are under TASK-13950.94 and TASK-13950.94.1.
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
