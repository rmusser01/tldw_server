---
id: TASK-16880
title: Clarify Notes Studio preview navigation and reflow (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Studio duplicates the editor title heading and stale action, and compresses the Cornell preview in narrow split panes. Keep the visible sheet title, mark up a labelled preview region, and keep controls usable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One workspace title heading and one plain edit action in preview and split, including stale sheets. Section headings and print title stay available.
- [x] #2 Verify long titles, sheet sections and controls fit narrow preview panes and retain the wide Cornell presentation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserves ADR-142 paper modes and the existing export document. Reproduced duplicate headings and stale actions in two red tests, and 1001px excess width at 320px. bunx vitest run --maxWorkers=2 NotesManagerPage.stage43 NotesManagerPage.stage44 NotesManagerPage.stage45 NotesUxRemediation.adr142 NotesManagerPage.stage2.editor-modes export-utils.test chat-notes-color-classes.guard.test.ts passed 71 tests across 7 files. Playwright Chrome with the real Studio component and seeded Cornell data verified the named region, long title and body, a single edit action, no overflow and wide columns at viewport widths 320/375/768/1024/1920 and narrow panes at 248 and 265px, including a light print preview toggle. No live server or manual screen reader. Shared hooks, scoped and strict TS, strict ratchet, copy lint and 5 tests and diff check passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep a single note title heading and label the Studio preview. Show one plain editing action. Fit Cornell columns to their pane and wrap long titles, content and actions.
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
