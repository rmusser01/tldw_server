---
id: TASK-16434
title: Preserve the backend CSRF challenge across standalone admin MFA login
status: Done
labels:
- admin-ui
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16436 exercised a disposable enrolled operator in real Chromium. Password login reached the verification prompt but the MFA request returned 403 because the standalone UI dropped the backend CSRF pair. Preserve the supported double-submit flow with the backend checks enabled.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise the login and verification routes, including browser submission, with no unrelated cookies forwarded. Preserve the optional no-challenge case.
- [x] #2 Verify sign-in against an enrolled disposable operator with CSRF enabled and the production admin build.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A real enrolled operator reached the MFA prompt then received HTTP 403 at the backend verification step with CSRF enabled. Three new tests failed on the original code. After the change, 14 focused Vitest tests passed. The production build, TypeScript, focused ESLint and real Chromium login passed. The test enrolls a disposable operator, signs in through a fresh browser, checks the user ID after the redirect and restores the fixture. No Python changed in this task. Bandit applies to the associated Python fixtures. Staging policy remains in TASK-16427. ADR required: no. Exercises existing contracts without changing architecture or CI policy (ADR-106).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The browser submits the backend challenge alongside its MFA code. The admin proxy forwards the cookie and header separately. Successful login clears the short-lived challenge and unrelated cookies stay local.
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
