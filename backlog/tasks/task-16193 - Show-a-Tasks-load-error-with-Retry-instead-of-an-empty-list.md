---
id: TASK-16193
title: Show a Tasks load error with Retry instead of an empty list
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- apps/packages/ui/src/components/Notes/NotesTasksWorkspace.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finding R2-TSK-02 (P1): the Tasks workspace had no error branch, and its query uses `retry: false`. A failed task fetch therefore looked exactly like "No tasks match the current filters", so a user with tasks could believe they had none.

ADR check: no ADR change. Semantic tokens only, the existing `common:retry` string, and the existing Notes error styling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed task fetch shows "Couldn't load tasks." as an alert with a Retry button
- [x] #2 The "No tasks match" empty state is not shown on failure
- [x] #3 Retry refetches and shows the list or the real empty state
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesTasksWorkspace.tsx`: a `tasksQuery.isError` branch between loading and empty. It is a `role="alert"` box with `data-testid="notes-tasks-error"`, styled like the other Notes error boxes (`border-danger/40 bg-danger/10 text-danger`), and Retry calls `tasksQuery.refetch()`.
- Tests: Vitest in `NotesUxRemediation.adr142.test.tsx`, "says tasks failed to load and offers Retry instead of an empty list (R2-TSK-02)". Red before the change (no alert).
- Live (`ux-audit/notes-round2/specs/04c-tasks-error.spec.ts`): the browser blocks `GET /api/v1/notes/tasks` with 503.
  - Both themes show the alert, and the empty state is hidden.
  - After unblocking, Retry shows the list.
  - Results in `out/p04c-light.json`, `out/p04c-dark.json` and `shots/p04c-*-tasks-error.png`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Tasks now distinguishes "failed to load" from "nothing here" and offers a retry. adr142 suite: 12/12 passed. Typecheck: no new diagnostics. Bandit: no Python touched.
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
