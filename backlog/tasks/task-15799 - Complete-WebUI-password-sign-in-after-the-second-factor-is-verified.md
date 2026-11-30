---
id: TASK-15799
title: Complete WebUI password sign-in after the second factor is verified
status: Done
labels:
- webui
- auth
references:
- https://github.com/rmusser01/tldw_server/pull/3810
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The supported multi-user password endpoint returns a temporary challenge to enrolled accounts. The real shared WebUI login service announced success on this response at dev 99bb66c1ae. Keep the sign-in pending until the user completes the authenticator or backup-code step on the original connection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Handle the password challenge as a pending sign-in, without session persistence, success notification or protected navigation until verification succeeds.
- [x] #2 Accept a valid authenticator or backup code. Allow retry after an incorrect code and cancellation before or during verification, and retire abandoned or changed targets.
- [x] #3 Preserve ordinary password, hosted cookie and API-key entry points. Exercise the shipped sign-in and Settings forms and the FastAPI contract for a synthetic enrolled account.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tracks TASK-15723.302. All 154 open PR path lists were checked. TASK-15680 covers distinct enrollment and magic-link/unlock backend work. The existing admin client already handles its separate login. The original shipping service probe was red on 99bb66c1ae.
The prompt is shared by the dedicated password form, connection Settings and onboarding. It keeps the temporary challenge in memory on its originating connection and allows explicit cancellation while verification is outstanding. An acknowledged session write permits the new signed-in principal to remount its own form. A form removed before that write retires its pending verification.
The historical probe was red on dev and is green here. Related suites passed 409 shared UI, 46 WebUI, 11 hosted proxy/admin and three existing FastAPI SQLite MFA tests. Chromium drove both shipping pages against a real local multi-user FastAPI with SQLite and Redis. Both cancelled, received another password 202, retried after a code 401, completed with a code 200 and read the authenticated profile with 200. Authenticator and one-time backup codes both worked. The success event fired once after verification. Both Chromium journeys also passed with connection-lifecycle PR #3802 applied separately.
TypeScript in both changed package scopes passed. ESLint reported zero errors and the same 297 existing shared warnings as dev. Bandit saw zero Python lines in the frontend-only changes. Hosted cookie and API-key controls used the existing frontend and proxy fixtures. Public hosted deployment was outside the live loopback fixture.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Enrolled accounts can finish password sign-in from the WebUI with an authenticator or backup code. An intermediate challenge leaves the user signed out. Retry, cancellation and changes of connection or form are handled before the existing success behavior runs.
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
