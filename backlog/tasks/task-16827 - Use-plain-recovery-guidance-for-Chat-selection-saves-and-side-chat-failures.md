---
id: TASK-16827
title: Use plain recovery guidance for Chat selection saves and side-chat failures
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared request errors for saving Chat excerpts and failed selection follow-ups under #3132 Q14.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed save uses localized next steps without displaying private errors or suggesting blind retries.
- [x] #2 Failed side-chat turns have an accessible error, while cancellation and retired requests remain silent.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the shared Chat error and cancellation helpers to existing selection controls. bunx vitest run --maxWorkers=2 Playground.horizon1e-selection-sidechat Playground.cockpit-controls server-error-message.test Message.routing-fallback.integration passed 110 tests including both save paths, partial responses, browser cancellation and stale selections. Shared hooks, scoped and strict TS, strict ratchet, diff and copy lint plus five copy tests passed. Bandit found no Python in the UI paths. Playwright at 320 and 1024px verified the side-chat partial answer stays visible on scope change, raw details are absent, and cancellation produces no alert. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show actionable guidance on failed saves and failed side-chat requests while retaining partial replies and ignoring cancellations.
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
