---
id: TASK-16543
title: Verify scoped workspace source creation in direct and worker transport tests
status: Done
labels:
- tests
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both capture transport tests currently reject the canonical POST used by addWorkspaceSource. The public scoped route admits GET and POST. Exercise the real client and worker without changing the production allowlist.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify canonical source creation carries the expected owner, credentials and JSON body over both transports.
- [x] #2 Reject unsupported source methods and malformed paths before dispatch. Reject stale credentials and changed principals.
- [x] #3 Verify the shared scope contract and both transport suites with no production diff.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new decision. This test-only change keeps existing route ownership and does not change the explicit capture behavior of ADR-066 or the Web Clipper identity mapping of ADR-036. Reproduce on dev, move POST into allowed cases, add invalid method and principal regressions, then run the suites.
Reproduced the two stale POST expectations on dev. The real addWorkspaceSource method sends POST with a JSON body. All 613 direct proxy, extension worker and route contract tests passed. Both test files passed scoped TypeScript and project ESLint (ten existing warnings in untouched lines). No production, documentation or Python changes for Bandit.
ADR required: no — test-only change preserving existing route ownership, ADR-066 explicit capture behavior, and ADR-036 Web Clipper identity mapping. Review follow-up (post-dev merge): preserved refreshToken='capture-refresh' when testing owner change so 412 isolates principal mismatch rather than missing refreshToken; added extension worker handoff assertion (runtimeId='extension-fixture') and ran owner-change rejection across both direct and worker transports; asserted Content-Type and AbortSignal on direct addWorkspaceSource dispatch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verify workspace source creation through the scoped API client and extension worker. Keep PUT and malformed paths rejected and refuse a changed owner before dispatch.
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
