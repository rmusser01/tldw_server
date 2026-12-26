---
id: TASK-16540
title: 'Admin UI: a sign-in click before hydration submits the password in the URL'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (live-c/report.md F3). A form without method=post submits with GET before hydration, putting the password in the URL.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The admin UI's password, API-key and MFA sign-in forms and the WebUI's sign-in and reset-password forms declare method=post.
- [x] #2 With JavaScript off, submitting the admin UI's sign-in form sends a POST whose URL has no query.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
Tests: admin-ui app/login/__tests__/page.test.tsx tests 12-13 and the MFA form assertion; login-page.test.tsx 15a; auth-reset-password.test.tsx 15b; admin-ui tests/e2e/login-and-mfa.spec.ts 'before hydration' (click and Enter) on installed Chrome: red GET on the pre-fix page, green POST. Walk-through L5: JS-off submit POST /login, no query, 200; password= in admin-ui.log 0; NV2 native POST /login 200. Commit: the F3 commit on fix/authnz-dev-findings (PR L). Bandit: not applicable (TypeScript only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The admin UI's password, API-key and MFA forms and the WebUI's sign-in and reset-password forms declare method=post, so a submit before hydration posts instead of putting the password in the URL.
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
