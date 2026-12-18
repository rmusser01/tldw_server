---
id: TASK-16538
title: 'WebUI: a browser with no account remounts the page when it connects or signs
  in'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (live-c/report.md F1). Causes: AccountQueryClientProvider's key (1c50e2b79e, #3802); the readiness gate's Fragment/div flip (e62f9dcd70, #3210); the link page's navigation, moved into a mounted child by 0ce89e71b1 (#4568).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A connection or sign-in from a browser that held no account (never connected, or signed out) keeps the query client and the mounted page; an account, organisation or API-key change, or any change from a browser that held an account (an invalidated session included), still replaces them.
- [x] #2 ServerReadinessGate keeps its children mounted when a session starts or ends.
- [x] #3 After the code, the link page lands on / (Active sessions for an unlock link) in a connected and in a never-connected profile, also when an account change remounts it; /onboarding-test keeps its code prompt after Connect.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
Tests: TldwApiClient.auth-commit.test.ts (first connection keeps the client; unreadable stored config replaces it), tldw-api-client.connection-sync.test.ts, query-client.readiness-authority.test.ts, TldwApiClient.initial-configuration.test.ts, ServerReadinessGate.nonblocking.test.tsx tests 6-7, auth-magic-link.test.tsx test 8. Walk-through 2026-12-16: L1 (connected profile, / in 0.1 s), L2 (never-connected, / in 0.2 s), L3 (onboarding prompt held, form stayed Multi User; completion verified with PR B's /auth/mfa/login CSRF exemption applied locally, since dev lacks it: TASK-15900). Commits: the three F1 commits and the final-review fixes on fix/authnz-dev-findings (PR L). Known limit: the browser extension still remounts on account-authority changes (D4: the predicate lives in updateConfig only). Bandit: not applicable (TypeScript only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
updateConfig flags firstConnection when neither the previous nor the stored config holds a credential (an unreadable stored config counts as an account), so the query client is kept and the page stays mounted when a browser with no account connects or signs in. ServerReadinessGate keeps one tree shape across ready and bypass, and the emailed-link page navigates after an unmount, so it still lands on / or Active sessions.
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
