---
id: TASK-16479
title: 'WebUI: a browser with no account remounts the page when it connects or signs
  in'
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (live-c/report.md F1). Causes: AccountQueryClientProvider's key (1c50e2b79e, #3802); the readiness gate's Fragment/div flip (e62f9dcd70, #3210); the link page's navigation, moved into a mounted child by 0ce89e71b1 (#4568).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A connection or sign-in from a browser that held no account (never connected, or signed out) keeps the query client and the mounted page; an account, organisation or API-key change, or any change from a browser that held an account (an invalidated session included), still replaces them.
- [ ] #2 ServerReadinessGate keeps its children mounted when a session starts or ends.
- [ ] #3 After the code, the link page lands on / (Active sessions for an unlock link) in a connected and in a never-connected profile, also when an account change remounts it; /onboarding-test keeps its code prompt after Connect.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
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
