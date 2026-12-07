---
id: TASK-16022
title: The admin step-up password check has no per-user limit
status: To Do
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
- [ ] #1 Wrong passwords on the step-up check are counted per administrator and refused after a limit, on SQLite and PostgreSQL
- [ ] #2 The count is kept although the request fails (see how TASK-15641 answers a wrong password without rolling the request transaction back)
- [ ] #3 Decide whether the step-up check shares the count of the self-service routes (attempt type current_password) or has its own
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
