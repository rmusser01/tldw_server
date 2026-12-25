---
id: TASK-15976
title: 'Account lock: minors left by the reviews of the burn-down clients PR'
status: Done
labels:
- authnz
- webui
dependencies:
- TASK-15700
updated_date: 2026-12-11 09:03
documentation:
- Docs/ADR/104-account-security-lock.md
references:
- https://github.com/rmusser01/tldw_server/pull/4568
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Small findings of the reviews of the account-lock burn-down clients pull request (TASK-15699, TASK-15700, TASK-15684) that were not fixed there. None blocks; each is either fixed or recorded as accepted in ADR 104.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each minor listed in the notes is fixed, or ADR 104 Known limits says why it is accepted
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Recheck the account-lock findings against current dev and keep baseline evidence.
2. Fix standalone admin actions and shared settings copy, then verify scoped client requests and protected operator interactions.
3. Verify emailed sign-in and reset recovery, Sentry redaction and session invalidation. Keep confidential data inside disposable test fixtures.
4. Verify AuthNZ fixture teardown, background services and timezone handling. Record any deployment-only limits in ADR 104.
5. Run focused regressions and static checks, review changes and record the outcome in TASK-15976.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-12-01. From the reviews of the burn-down clients pull request: the lock confirmation's fifth line says "To come back, open that link" when the server lists no address for the unlock mail (it lists at least one whenever lock is available); admin-ui's client method for the unlock route has no request-level test, and neither its unlock handler nor its activate handler has an in-flight guard; after a sign-in from an emailed link whose navigation fails the page does not say the sign-in worked, and the reset page has no recovery at all after a failed navigation; the Sentry scrub does not match a token in JSON nested inside a JSON string or in a URL-encoded pair, redacts the word after "token:" in prose, and leaves new_password, mfa_token, access_token and refresh_token values in place; the reset page shows the server's raw detail after "Choose a different password."; the link page says "This browser is already signed in to this account" for a session the server has ended while its tokens are unexpired; the settings layout's h1 and the Active sessions page's h2 both read "Active sessions"; locale key settings.json admin.users.lockedSince uses {{time}} where the file's other keys use {name}; neither admin unlock dialog says that an account its owner locked may be compromised and that an unlock brings its password back; isolated_test_environment does not drop its database when setup raises after the database is created; test files that start the app themselves keep the provider-override refresh service, and a test that makes the app refresh the override store turns its expiry back on; refreshSessionInvalidationKey compares the server address as raw text while other code normalises it; on PostgreSQL the session and API-key times are UTC only while the database session's time zone is UTC (SHOW TimeZone was not checked on a deployment); two frontend test files fail under machine load on plain dev as on the branch: apps/tldw-frontend/__tests__/pages/auth-links-never-connected.test.tsx (its first sign-in loads the sign-in client on demand and takes 0.7 to 1.0 seconds of the 1 second default wait) and apps/packages/ui/src/components/Option/Admin/__tests__/ServerAdminPage.user-results.test.tsx (tests of 2 to 4 seconds each).
Rechecking the original account-lock review items against dev at eac8632468 in the account-lock worktree.
Verification on the cleanup branch: 1,117 standalone admin Vitest tests, the production build, TypeScript, and 10 Chromium smoke tests passed. The shared admin, settings, and locale suites passed 90 tests. The expanded WebUI auth run passed 228 tests, including real-client sign-in and password-reset regressions. Focused Sentry, refresh invalidation, and notification assertions passed. A wider run reproduced one dev failure in background-proxy.web-refresh.test.ts, where the request-capture test's console assertion receives Dexie debug messages. All 183 targeted backend tests passed. Eight ran against a disposable PostgreSQL 16 database configured with a Pacific/Kiritimati default and covered fixture teardown and UTC timestamps. Bandit reported no new findings in the changed Python scope. The PostgreSQL check used a local instance.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Guarded standalone user status mutations and added coverage of the existing unlock guard and request. Updated both admin dialogs, account-lock copy, the sessions heading, and the locale format. Kept emailed sign-in and reset recoverable after navigation failure and serialized same-page submissions when a replacement link arrives. Confirmed existing sign-in with the server and mapped reset errors to recognized password requirements. Extended diagnostic credential redaction and normalized refresh invalidation by server address. Made AuthNZ test setup clean up failed databases and preserve fixture override expiry. Set both managed PostgreSQL pools to UTC. ADR 104 records how older markers and historical timestamps are handled.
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
