---
id: TASK-17061
title: 'Stop two tests failing at random: usage token filter and refreshable login'
status: In Progress
labels:
- tests
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two test-only races failed CI on release PR #5884. The admin usage test selects token 12 before the token options, which load separately from the heading, have arrived. The PostgreSQL session cleanup test registers with a random token that the password policy rejects when it contains a sequential run (measured 1.49% of 100000 tries). Product behavior is correct in both cases.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The usage token filter test passes when the token metadata reply arrives late
- [x] #2 The PostgreSQL refreshable login test always registers with a password the active policy accepts
- [x] #3 No product code, password policy or timeout changes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no, test-only changes. Admin usage test: with the token metadata reply delayed 150 ms the old test fails with the CI error (Value 12 not found in options) and the new one passes; the full file passed six consecutive runs. It failed CI twice in a row on PR #5884. Login test: a forced password containing abc makes the old test fail at registration (400 == 200), as in CI; the fixed test passes on PostgreSQL. The old password style was rejected in 1485 of 100000 tries, the new one in 0. The SQLite sibling uses a fixed password and needs no change. Known local failure: the untouched test_cap_backlog_is_evicted_in_one_creation_postgres took 5.012 s and 5.006 s against its 5 s limit on the local machine; not investigated further here.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wait for the token option before selecting it, and generate the test password with PasswordService.generate_secure_password so the policy always accepts it.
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
