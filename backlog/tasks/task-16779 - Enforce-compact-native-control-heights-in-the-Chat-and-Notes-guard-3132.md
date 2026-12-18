---
id: TASK-16779
title: Enforce compact native control heights in the Chat and Notes guard (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared Chat and Notes scan still finds 24px and 36px actions in the Buddy controls, workspace composer and settings help. Adopt named control sizes without shrinking large touch or avatar targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject off-scale named heights below 44px on compact native controls across both clients with regression coverage, leaving larger visual buttons and the full advisory report intact.
- [x] #2 Align the remaining actions with named sizes and verify their layout and behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing native control findings in the scoped Chat and Notes guard, keeping the repo-wide ADR-098 report advisory. bunx vitest run --maxWorkers=2 drift-rules drift-cli drift-report BuddyManagementModal BuddyShellDock BuddyShellHost settings-layout- WorkspaceChatPanel Sidebar.server-only-history antd-theme.accessibility chat-notes-color-classes.guard.test.ts passed 579 tests after the new guard identified four controls. Playwright Chrome on the dock and isolated button JSX from the three other components at 320/375/768/1024/1920 with and without touch verified heights, both edges of the dock action, keyboard callbacks and no overflow. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
Formerly task-16548 on the #3132 branch. Renumbered by TASK-16775 to preserve the unrelated dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check compact native action heights, enlarge Buddy, Help and workspace Send controls, and position the Buddy menu alongside the avatar so it stays reachable.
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
