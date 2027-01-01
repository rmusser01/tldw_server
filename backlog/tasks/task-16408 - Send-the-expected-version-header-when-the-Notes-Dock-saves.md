---
id: TASK-16408
title: Send the expected-version header when the Notes Dock saves
status: Done
labels:
- ui
- notes
- bug
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- apps/packages/ui/src/components/Common/NotesDock/NotesDockPanel.tsx
- tldw_Server_API/app/api/v1/endpoints/notes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finding R2-XS-03 (P1, new in Phase 2, pre-existing on origin/dev). `PUT /api/v1/notes/{id}` requires the `expected-version` header (`notes.py` update_note, `Header(...)`), but the Notes Dock sent the version as `?expected_version=`. So every dock save of a note that had been saved before failed with 422 "Field required", and dock edits to existing notes never reached the server. The dock tests mocked the same wrong path, so they passed.

ADR check: no ADR change; the client now follows the existing optimistic-locking contract the Notes page already uses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dock PUT goes to /api/v1/notes/{id} with expected-version set to the note version
- [x] #2 Dock tests mock the server's real contract
- [x] #3 A live dock edit of a saved note reaches the server and shows on /notes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesDockPanel.tsx`: the PUT uses the plain note path and adds the `expected-version` header when a version is known.
- Other `?expected_version=` callers were checked:
  - The Notes page sends the header as well on PATCH and DELETE.
  - Restore takes a query parameter on the server (`Query(...)`), so it is correct as is.
  - Persona's call is a different endpoint and out of scope.
- Tests:
  - New Vitest: `NotesDockPanel.stage4.cache-sync.test.tsx`, "sends the note version as the expected-version header the server requires (R2-XS-03)". Red before the change.
  - Updated to the real contract, and red before the change: the PUT mocks in `NotesDockPanel.stage4.cache-sync.test.tsx` and `NotesDockPanel.task-backed-todos.test.tsx` (its version-conflict test failed).
- Live:
  - Before (curl): `PUT ...?expected_version=1` returned 422 `{"loc":["header","expected-version"],"msg":"Field required"}`.
  - After (`ux-audit/notes-round2/out/p07c-open-in-notes-save.json`): the dock PUT returned 200 with the header. The server holds the edit at version 2, and `/notes?note=<id>` shows it (`out/p07d-check.json`).
Renumbered from TASK-16191 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16191.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes Dock saves of existing notes work again. NotesDock Vitest: 10 files, 71 tests passed. Typecheck: no new diagnostics. Bandit: no Python touched.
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
