---
id: TASK-16205
title: Collapse the Add task form and use a date input
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- backlog/tasks/task-16200 - Notes-round-2-remaining-backlog-P2-P3.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-TSK-04 (P2, M). The Add-task form is a permanent 4-row block, the due date is free text, and the target-note picker lists only the current page.

ADR check: ADR-039 Tasks scope; no change expected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The form is collapsed behind Add task
- [x] #2 Due date uses `<input type="date">`
- [x] #3 The target-note picker searches the server
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesTasksWorkspace`: the create form sits behind an "Add task" button (`notes-tasks-create-open`). It opens with focus in the task field, closes with Cancel, and stays open after a save so several tasks can be added.
- The due date is `type="date"` in both the create and edit forms, which now share the "Due date" label. The value format (YYYY-MM-DD) is unchanged.
- The target picker is searchable. A typed query searches note titles on the server (`searchNotesByTitle`, 250 ms debounce, stale answers dropped); an empty query falls back to the loaded page. The chosen note stays listed and labelled when it is not on the page. Search results live in component state, not the shared query cache, so nothing outlives the account that asked.
- Tests: 1 new (collapsed, date type, server search); 3 adr142 tests now open the form first. 10 task files, 275 tests. Typecheck: no new diagnostics.
- Live (`p26-before` → `p26-after`, 1280, `/notes?view=tasks`): see the table below.
- Bandit: no Python touched.

| Measure | Before | After |
|---|---|---|
| Space above the task list | 146 px form | 24 px button |
| First task row | y = 364 | y = 242 |
| Due field | `type=text` | `type=date` |
| "Design note 561" (not on the loaded page) | 0 requests, not offered | 1 title search, offered |
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Add task is one button until used, takes a real date, and can target any note in the library.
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
