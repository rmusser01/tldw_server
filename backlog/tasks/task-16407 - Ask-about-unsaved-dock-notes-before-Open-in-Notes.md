---
id: TASK-16407
title: Ask about unsaved dock notes before Open in Notes
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- apps/packages/ui/src/components/Common/NotesDock/NotesDockPanel.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finding R2-XS-01 (P1): the Notes Dock's "Open in Notes" closed the dock and navigated straight away, with no unsaved-changes guard. Close, by contrast, asks Save / Discard / Cancel. A dirty dock edit was silently dropped, and /notes showed the older saved body (`ux-audit/notes-round2/out/p07d.json`).

Finding R2-VIS-03 (P2, rides along in the same file): the dock used the undefined Tailwind tokens `text-warning` and `bg-warning`, so the task-sync warnings and the unsaved dot rendered unstyled. The defined token is `warn`.

ADR check: no ADR change. The dock keeps its existing unsaved-notes modal and testids; semantic tokens only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With unsaved dock notes, Open in Notes shows the Unsaved notes choice and does not navigate yet
- [x] #2 Save & Close and Discard navigate to the note after closing; Cancel stays in place
- [x] #3 With nothing unsaved, Open in Notes navigates as before
- [x] #4 No undefined warning tokens remain in the dock
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesDockPanel.tsx`:
  - "Open in Notes" goes through `handleRequestClose` and records the target in `navigateAfterCloseRef`.
  - The Save and Discard choices close and then navigate. Cancel, and a plain Close, clear the target.
  - `text-warning` and `bg-warning` become `text-warn` and `bg-warn`.
- Tests:
  - Vitest: `NotesDockPanel.stage1.accessibility.test.tsx`, "asks about unsaved dock notes before opening the Notes page (R2-XS-01)". It was red before the change (no dialog appeared).
- Live, with `ux-audit/notes-round2/specs/07c-dock-after.spec.ts`:
  - Before (`out/p07d.json`): the URL changed to /notes at once and no modal appeared.
  - After (`out/p07c-open-in-notes-discard.json`): the page stays on /chat with the Unsaved notes modal open. Discard then opens `/notes?note=<id>`.
- Found while verifying: dock Save of an already-saved note fails with 422, because the dock sends `?expected_version=` and the server requires the `expected-version` header. That is pre-existing on origin/dev and fixed separately as R2-XS-03 (TASK-16191).
Renumbered from TASK-16190 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16190.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Open in Notes now protects unsaved dock edits the same way Close does, and the dock's warning text uses a defined token. NotesDock Vitest: 10 files, 70 tests passed. Typecheck: no new diagnostics. Bandit: no Python touched.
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
