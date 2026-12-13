---
id: TASK-16179
title: Move More tools to the chat composer bottom bar
status: Done
labels:
- webui
- chat
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make the existing More tools menu reachable from the /chat composer bottom bar without opening the Tools tray.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 More tools sits immediately before the history control in the bottom bar and remains accessible with the Tools tray collapsed.
- [x] #2 The trigger continues to open its existing menu on desktop and mobile.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
This is a scoped layout change within the existing composer. The existing menu and persistence controls retain their contracts, so no ADR is needed.
Verified all 111 focused Vitest tests, scoped ESLint, and the mobile Chromium sticky-composer smoke test. The desktop Chromium capture shows More tools immediately left of History, and the dark-theme smoke passed the /chat checks before timing out on the later /chatbooks heading. The real-server cockpit suite was listed but not run. Bandit found no Python files in scope.
Draft PR [#4561](https://github.com/rmusser01/tldw_server/pull/4561) targets dev. Scoped ESLint passed on the PR branch. The focused Vitest run passed 110 of 111 tests, and the Ctrl+Shift+U New Chat failure reproduced with the untouched dev toolbar. ADR-151 governs the existing chat workbench. The toolbar placement requires no new ADR.
Resolved the New Chat regression test on the PR branch. It now verifies Ctrl+Shift+U preserves the current chat when focus is in the composer and resets the conversation when focus is on a toolbar control. All 111 focused tests and scoped ESLint passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved the existing More tools trigger into the composer bottom bar, immediately before History. It can be opened with the Tools tray collapsed. Updated the desktop and mobile keyboard coverage and cockpit toolbar assertions.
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
