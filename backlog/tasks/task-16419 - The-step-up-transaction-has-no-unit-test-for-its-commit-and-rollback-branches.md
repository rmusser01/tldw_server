---
id: TASK-16419
title: The step-up transaction has no unit test for its commit and rollback branches
status: To Do
labels:
- authnz
- admin
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the PR A task review of TASK-16022. admin_guardrails_service.step_up_transaction commits and then re-raises on StepUpPasswordRefused, and rolls back on any other exception. Only route-level tests reach it (tests/AuthNZ_SQLite/test_admin_step_up_token_sqlite.py and its PostgreSQL module). tests/Admin/test_admin_guardrails_service.py has no unit test that a non-refusal exception rolls back, that a refusal commits and re-raises, or that verify_privileged_action's wrong-password branch counts through identity_write_limits.count and raises StepUpPasswordRefused. revoke-one, mfa/disable and the shared BYOK delete are covered only through the shared context manager.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A unit test shows step_up_transaction commits and re-raises StepUpPasswordRefused, and that a write made inside it is gone after any other exception.
- [ ] #2 A unit test shows verify_privileged_action counts a wrong password and raises StepUpPasswordRefused, and over the limit answers 429 with Retry-After without checking the password.
- [ ] #3 A test over every verify_privileged_action caller fails if one runs the step-up on get_db_transaction without returning StepUpPasswordRefused as its response (the count would be rolled back) or outside step_up_transaction.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
