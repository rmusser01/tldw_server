---
id: TASK-16404
title: Open the Tasks workspace from /notes?view=tasks links
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finding R2-TSK-01 (P1). A `/notes?view=tasks` link never opened Tasks. On the first render, the view reporter sent the stale `list` back to the route before the route-driven switch to `tasks` landed. The address lost `view=tasks` and the view fell back to List. In jsdom the two effects ping-ponged until the worker ran out of memory.

ADR check: restores ADR-142 consequence 6 (Tasks is addressable at /notes?view=tasks); no ADR change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Loading /notes?view=tasks shows the Tasks workspace and keeps view=tasks in the address
- [x] #2 Leaving Tasks still removes view=tasks from the address
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesManagerPage.tsx`: `routeTasksPendingRef` is set when the route asks for Tasks. The reporting effect stays quiet until `listViewMode` is `tasks`, then reports as before.
- Vitest: a route test in `NotesManagerPage.stage28.note-address.test.tsx` that opens Tasks and goes Back to notes. Before the fix the worker ran out of memory (an effect ping-pong); after it, the test passes.
- Playwright: `e2e/ux-regression/notes-round2.spec.ts` R2-TSK-01, passing against a live stack.
- Live: before, the URL was rewritten to /notes and the workspace never showed (`ux-audit/notes-round2/out/p04.json`). After: `/notes?view=tasks` with the workspace visible (`out/p04b.json`, `shots/p04b-tasks-deeplink-after.png`).
Renumbered from TASK-16186 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16186.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Tasks deep link works. Typecheck shows no new diagnostics (same 32 pre-existing). Bandit: no Python touched.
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
