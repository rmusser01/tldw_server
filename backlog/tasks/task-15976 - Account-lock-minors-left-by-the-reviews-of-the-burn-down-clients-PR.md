---
id: TASK-15976
title: 'Account lock: minors left by the reviews of the burn-down clients PR'
status: To Do
labels:
- authnz
- webui
dependencies:
- TASK-15700
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Small findings of the reviews of the account-lock burn-down clients pull request (TASK-15699, TASK-15700, TASK-15684) that were not fixed there. None blocks; each is either fixed or recorded as accepted in ADR 104.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each minor listed in the notes is fixed, or ADR 104 Known limits says why it is accepted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-12-01. From the reviews of the burn-down clients pull request: the lock confirmation's fifth line says "To come back, open that link" when the server lists no address for the unlock mail (it lists at least one whenever lock is available); admin-ui's client method for the unlock route has no request-level test, and neither its unlock handler nor its activate handler has an in-flight guard; after a sign-in from an emailed link whose navigation fails the page does not say the sign-in worked, and the reset page has no recovery at all after a failed navigation; the Sentry scrub does not match a token in JSON nested inside a JSON string or in a URL-encoded pair, redacts the word after "token:" in prose, and leaves new_password, mfa_token, access_token and refresh_token values in place; the reset page shows the server's raw detail after "Choose a different password."; the link page says "This browser is already signed in to this account" for a session the server has ended while its tokens are unexpired; the settings layout's h1 and the Active sessions page's h2 both read "Active sessions"; locale key settings.json admin.users.lockedSince uses {{time}} where the file's other keys use {name}; neither admin unlock dialog says that an account its owner locked may be compromised and that an unlock brings its password back; isolated_test_environment does not drop its database when setup raises after the database is created; test files that start the app themselves keep the provider-override refresh service, and a test that makes the app refresh the override store turns its expiry back on; refreshSessionInvalidationKey compares the server address as raw text while other code normalises it; on PostgreSQL the session and API-key times are UTC only while the database session's time zone is UTC (SHOW TimeZone was not checked on a deployment); two frontend test files fail under machine load on plain dev as on the branch: apps/tldw-frontend/__tests__/pages/auth-links-never-connected.test.tsx (its first sign-in loads the sign-in client on demand and takes 0.7 to 1.0 seconds of the 1 second default wait) and apps/packages/ui/src/components/Option/Admin/__tests__/ServerAdminPage.user-results.test.tsx (tests of 2 to 4 seconds each).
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
