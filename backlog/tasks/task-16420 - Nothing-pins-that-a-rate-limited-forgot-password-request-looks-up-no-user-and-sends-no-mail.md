---
id: TASK-16420
title: Nothing pins that a rate-limited forgot-password request looks up no user and
  sends no mail
status: To Do
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the PR A Task 3 review of TASK-16127. forgot-password answers a rate-limited request with the same generic message as an allowed one, so the response cannot reveal whether an account exists. test_forgot_password_rate_limited_returns_generic_message (tests/AuthNZ/unit/test_auth_endpoints_extended.py) checks only that message, so a change that looked the user up or sent mail before honouring the denial would still pass. Pre-existing. Fix: give the test recording stubs for the database and the mailer and assert the denied request uses neither.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The rate-limited forgot-password test fails if the denied request looks up the user or sends mail; show it failing by moving the lookup above the deny check, then restore it.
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
