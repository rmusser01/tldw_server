---
id: TASK-16539
title: 'WebUI: a slow but successful sign-in reads as a failure'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (live-c/report.md F2). The client's 10 s default timeout gives up on a slow but successful sign-in, and the session the server created is orphaned.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Password sign-in, the MFA code step, emailed-link sign-in, password reset and registration wait up to 60 s for the server.
- [x] #2 A code step that gets no answer says the server did not answer in time and to sign in again.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
Tests: TldwAuth.email-links.test.ts (five calls carry timeoutMs 60000; fake-timer case still pending at 10 s), login-page.test.tsx (status 0 shows tldw.mfa.noAnswer). Not walked live (ruling 6). Commits: the F2 commit and the final-review fixes on fix/authnz-dev-findings (PR L). Known limits: the token refresh stays at 10 s; the fixed 60 s overrides a configured requestTimeoutMs above 60000; the no-answer copy also shows for immediate network errors (all status 0). Bandit: not applicable (TypeScript only).
Review fixes: read live route state from SingletonRouter.router + module-scoped activeMagicLinkToken so post-unmount redirects cannot hijack navigation or overwrite replacement tokens stripped from router.query; updated auth-magic-link.test.tsx next/router mock to clone per-render snapshots matching makePublicRouterInstance and verify remounted replacement token stripping; paired waitForRequest with submit action in login-and-mfa.spec.ts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Password sign-in, MFA completion, emailed-link redemption, password reset and registration wait up to AUTH_SUBMIT_TIMEOUT_MS = 60 s, and a code step with no answer says the server did not answer in time and to sign in again.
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
