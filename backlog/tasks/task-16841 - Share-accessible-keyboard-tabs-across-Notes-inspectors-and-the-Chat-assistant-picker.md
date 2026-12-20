---
id: TASK-16841
title: Share accessible keyboard tabs across Notes inspectors and the Chat assistant
  picker
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N24, make Notes inspector sections keyboard accessible, preserve a single content mount, and share horizontal tab behavior across Notes and Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Arrow keys, Home and End move focus and selection across available tabs on all three surfaces. Modified shortcuts remain untouched.
- [x] #2 Use valid per-instance tab and panel relationships, a single tab stop and visible focus. Keep content and focus usable when Notes sections disappear.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing Notes and Chat controls and tab behavior. bunx vitest run --maxWorkers=2 NotesUxRemediation.adr142 NotesGraphInspector NotesGraphRelationshipsView NotesGraphWorkspace NotesEditorPane NotesManagerPage.stage28 AssistantSelect CharacterControlsSheet RolePlaySetupDrawer passed 473 tests. Shared hooks lint, strict TS, strict ratchet, scoped TS, copy lint and five tests and diff checks passed. Bandit found no Python in touched paths. Mounted Chrome verified tab navigation, RTL, modifiers and focus recovery at 320, 1024 touch and desktop, 1440 and assistant picker at 320 and 1024.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared keyboard tab navigation across the Notes rail, graph inspector and Chat assistant picker. Scoped panel relationships and graph conversion focus to the current instance.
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
