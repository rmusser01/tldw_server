---
id: TASK-16763
title: Open Notes and Chat action submenus with Space (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared menu skips submenu triggers on Space. Support entry into Notes Copy and Export submenus with focus on their first available item.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Space opens a submenu and focuses its first enabled child without selecting it.
- [x] #2 Preserve modifier, composition, repeat, Escape and leaf selection behavior.
- [x] #3 Verify keyboard navigation with Ant Design and in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend existing keyboard behavior in the shared MenuButton.
Both click and hover submenu tests initially failed on Space. A separate parent shortcut assertion caught Enter propagation. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=2 MenuButton.test NotesEditorHeader MessageActionsBar chat-notes-color-classes.guard passed 107 tests. Shared hooks lint, strict TS, strict ratchet, scoped UI tsc and git diff --check passed. Playwright Chromium with the real NotesEditorHeader and stub feature flags and tutorial store at 375 and 1200px verified ArrowDown, Space into Copy, Escape back, Space into Export and Markdown selection exactly once with trigger focus restored. No Python changes for Bandit. Native speech checks remain separate.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Space follows Ant Design submenu entry and focuses the first available child. The menu consumes the resulting Enter before parent keyboard shortcuts run.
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
