---
id: TASK-16023
title: A self-service email change to an address another account holds answers 500
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PUT /users/me and PATCH /users/me/profile (v1 and v2) with the right password and an address that another account already holds fail on the unique constraint of users.email; the violation is not handled and the answer is a 500. A 409 that says the address is taken would tell any signed-in user which addresses are registered, so the answer is a product choice: for example the same refusal as email_recently_released, or a generic 'this address cannot be used'. Found by reading the code during the plan review of TASK-15641 and not reproduced by a test: the first step of this task is a test that shows it. The email-change cap does not count such a failed change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test shows what the routes answer today when the new address belongs to another account
- [ ] #2 The owner decides what a signed-in user is told in that case
- [ ] #3 The routes answer with that refusal instead of a 500, on SQLite and PostgreSQL, and a test pins it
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
