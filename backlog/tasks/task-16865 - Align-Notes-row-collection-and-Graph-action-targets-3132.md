---
id: TASK-16865
title: Align Notes row, collection and Graph action targets (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the shared compact and large control sizes to the remaining Notes controls identified by the drift scan while keeping touch targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selection, pin, linked Chat and collection removal use at least 28px targets with 44px coarse pointer targets.
- [x] #2 Graph preview opens the editor from a wrapping 40px control and all actions remain usable on narrow screens.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing control sizes and AX-16 touch behavior. bunx vitest run --maxWorkers=2 NotesListPanel NotesSidebar NotesGraphWorkspace chat-notes-color-classes.guard.test.ts drift-rules.test.ts passed 355 tests. Chrome Playwright with seeded Notes data and secondary controls mocked verified measured sizes, click selection, P/C shortcuts, Graph editor and collection removal, and no page overflow at 320/375/768/1024/1920 on fine and coarse pointers. Advisory scan found three fewer control height candidates across 4153 files. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use 28px row and collection targets and a 40px Graph action with 44px touch minimums.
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
