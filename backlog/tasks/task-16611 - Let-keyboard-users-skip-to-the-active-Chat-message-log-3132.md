---
id: TASK-16611
title: Let keyboard users skip to the active Chat message log (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The full-page Chat skip target is a region before several toolbars and the side panel has no direct message skip link. Expose the shared workspace skip link when a navigable log mounts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Skip directly to the active log in full Chat and the side panel, preserving the URL and Alt+Arrow navigation.
- [x] #2 No dead links during empty chats or unmounted transcripts. Verify focus behavior and regressions in both layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing workspace links and log keyboard contracts are reused without additional history reads or navigation changes. Three tests first failed on the missing link. The side-panel main extraction retains the inert boundary and tightens the file and function limits under ADR-325. Updated the narrow-layout assertion to check both the route and extracted main. bunx vitest run --maxWorkers=2 Playground.transcript-log.integration body.message-memo PlaygroundWorkbenchSlot Playground.cockpit-rail VirtualChatTimeline sidepanel-chat.ownership sidepanel-chat.narrow-layout sidepanel-chat.open-server-chat-tabs chat-notes-color-classes.guard.test.ts passed 401 tests in 12 files. Copy lint against origin/dev and 8 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint (7010 files) and diff checks passed. Chrome node /private/tmp/work610/browser.cjs passed both client styles at 320/768/1024/1440/1920px with the real cockpit, side-panel main and virtual log using sample turns. Checked visibility, Enter, unchanged URL, Alt+Down, empty state and inert overlay. Actual side-panel body covered in Vitest. No physical screen reader test. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keyboard users can skip to the active Chat messages in both layouts. Empty and unmounted logs remove their links.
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
