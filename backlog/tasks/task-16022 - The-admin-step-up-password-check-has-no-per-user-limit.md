---
id: TASK-16022
title: The admin step-up password check has no per-user limit
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
verify_privileged_action (services/admin_guardrails_service.py) checks the administrator's password for privileged actions (security unlock, PUT /admin/users/{id} on the administrator's own row, and the others that take admin_password). A wrong password there is not counted: the per-user limit of TASK-15641 covers only the self-service routes. A stolen administrator session can guess the password through these routes without limit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Wrong passwords on the step-up check are counted per administrator and refused after a limit, on SQLite and PostgreSQL
- [x] #2 The count is kept although the request fails (see how TASK-15641 answers a wrong password without rolling the request transaction back)
- [x] #3 Decide whether the step-up check shares the count of the self-service routes (attempt type current_password) or has its own
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Criterion #3 decision: the step-up check shares the self-service routes' count (attempt type current_password, identifier user:<id>, 5 in 15 minutes): one password, one guess budget; a separate count would give a stolen session a second budget.
The count is kept two ways: the three admin routes that run on the request transaction (PUT /admin/users/{id}, reset-password, mfa/require) return the 403 as a response so the transaction commits; the others raise StepUpPasswordRefused inside step_up_transaction, which commits and then raises. DELETE /admin/users/{id} runs the deactivation in the same transaction.
PostgreSQL overshoot (ADR 104 Known limits): the step-up holds no row lock on the administrator's row (it would add a deadlock path, TASK-16076), so N simultaneous wrong passwords can all pass the check before any is counted: up to 4+N are checked before the 429. SQLite is exact. A pg_advisory_xact_lock on the count's key would make it exact.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wrong step-up passwords count toward the per-user wrong-current-password limit; over it the check answers 429 with Retry-After before checking the password. Commit cdbb2f2f4d. Tests: AuthNZ_SQLite/test_admin_step_up_token_sqlite.py::test_wrong_step_up_passwords_are_counted_on_every_route_and_shared, Admin/test_admin_guardrails_service.py, and the PostgreSQL step-up tests. DoD #4: ruff S rules; Bandit not installed locally.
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
