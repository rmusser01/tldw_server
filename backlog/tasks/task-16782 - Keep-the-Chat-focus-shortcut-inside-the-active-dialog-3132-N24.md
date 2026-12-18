---
id: TASK-16782
title: Keep the Chat focus shortcut inside the active dialog (#3132 N24)
status: Done
labels:
- accessibility
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The full workspace trial shows Shift+Escape moving focus from Quick note into the Chat composer behind the open dialog. Respect the active dialog when handling configurable composer focus shortcuts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the focus escape with the configured shortcut and Quick note wikilink test.
- [x] #2 Keep the dialog editor focused without suppressing the normal Chat shortcut outside dialogs.
- [x] #3 Verify keyboard behavior in the WebUI and run the shortcut tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Scope the existing focus action to the active dialog without changing shortcut bindings or persistence.
Reproduced Shift+Escape taking focus in Quick note in Chromium and two failing unit cases. In apps/packages/ui, vitest run --maxWorkers=2 hooks/keyboard/ NotesDockPanel passed 115 tests. In apps/tldw-frontend, playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 passed 31/31 including the initial dark Chat startup timeout. Scoped TypeScript, shared hooks lint (7035 files), strict tsc, strict ratchet (37 files), ID check and diff checks passed. No Python for Bandit. Native screen-reader verification remains pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the configurable focus shortcut within the current dialog and leave handled keystrokes alone. Preserve normal focus and caret placement when the composer and shortcut share a dialog or the main page.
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
