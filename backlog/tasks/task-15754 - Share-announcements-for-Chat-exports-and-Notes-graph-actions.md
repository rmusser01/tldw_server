---
id: TASK-15754
title: Share announcements for Chat exports and Notes graph actions
status: Done
labels:
- frontend
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html
- https://github.com/rmusser01/tldw_server/pull/3769
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the shared live announcer slice of N24 in GitHub #3132. Mount announcement regions for Chat export toasts in the WebUI and extension shells, and reuse the same polite live region for inline Notes Graph feedback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 AppShell hosts stable polite and assertive regions and can announce consecutive actions with the same text.
- [x] #2 Chat export results are announced alongside their visible message. A retired export produces no announcement.
- [x] #3 Notes Graph action outcomes use the shared polite region inside the graph workspace. Cover both app shells and both action paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The new provider follows the existing AppShell composition and mirrors current Ant Design status feedback for the action paths specified in the UX review. It introduces no dependency or durable application boundary.
Plan: (1) reproduce the missing Chat export announcements. (2) Mount two stable announcement regions in AppShell and connect the existing Chat export and Notes tag feedback. (3) Verify the provider across both shell modes, the two action paths, and native browser accessibility markup before the local commit.
Refined the Notes integration after review. Tag management needs an in-dialog announcement while its modal stays open. The Notes Graph already has inline link, suggestion and run feedback, so it adopts the shared live region in this slice. The WebUI AppProviders and extension AppShell each host app-level announcements.
Verification on remote dev 99bb66c1ae: 118 shared UI tests and nine WebUI tests passed. Chromium verified the real Ant Design toast, polite and assertive regions, repeated feedback, focus retention and expiry. The regression tests covered batched and repeated messages, retired exports, both shell entry points, and the Notes Graph relationship action. Scoped ESLint, WebUI typecheck, diff check and Bandit passed. The shared UI typecheck reports the two existing Watchlists test diagnostics. File-level merge checks with PRs #3700 and #3725 passed.
Resolved the merge with dev cd42402a6a by retaining the current account-scoped query provider and adding the announcer import. The shared UI shell, export, and Notes Graph suites passed 44 tests. The WebUI provider suites passed 18 tests, including account changes and token rotation. The WebUI typecheck and scoped lint passed, and shared UI typecheck matched the 12 dev diagnostics. Bandit found no Python files in the changed shell scope.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Mounted shared polite and assertive status regions in the WebUI and extension shells. Chat export results mirror existing Ant Design messages and use the current-operation checks to suppress retired feedback. Notes Graph uses the same live-region implementation for link and suggestion outcomes inside the workspace.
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
