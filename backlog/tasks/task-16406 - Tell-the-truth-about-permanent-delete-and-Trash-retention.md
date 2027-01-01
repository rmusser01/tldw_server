---
id: TASK-16406
title: Tell the truth about permanent delete and Trash retention
status: Done
labels:
- ui
- notes
- ux
- sync
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Findings R2-SAF-01 (P1) and R2-SAF-02 (P1, Backend-UI gap).
- The permanent-delete and Empty Trash dialogs promised that "cloud backup history remains governed by your sync retention policy". Under the ADR-142 2026-12-10 amendment, purge publishes tombstones and synced devices delete their copies.
- `GET /api/v1/notes/trash` reports `trash_retention_days`, but the UI never said that Trash empties itself.

ADR check: aligns the UI with the ADR-142 2026-12-10 amendment (sync_retention_active deprecated; 30-day retention). Purge and Empty Trash behaviour, confirmDanger and Sync handling are unchanged (ADR-037/038/065).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Delete permanently and Empty Trash dialogs say synced devices remove their copies and the action can't be undone; no cloud-backup promise remains
- [x] #2 Trash states the retention period when the server reports one, and says nothing when it reports null
- [x] #3 The deprecated sync_retention_active success branch is removed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesManagerPage.tsx`:
  - New dialog copy.
  - The `sync_retention_active` success branches are removed. Its type fields in `services/notes-workspace.ts` are dropped; nothing else reads them.
- `useNotesListManagement.tsx`: the trash fetch keeps `trash_retention_days` as `trashRetentionDays`.
- `NotesTrashGuidance.tsx`: shows "Notes in Trash are deleted permanently after N days." (singular form included) when it is not null.
- The new strings use `defaultValue`. The purge and Empty Trash keys had no locale entries, so the defaults were already what users saw.
- Tests:
  - Vitest: 3 cases in `NotesManagerPage.nl15.trash-polish.test.tsx`. That file's `t` mock now interpolates `{{name}}`.
  - Playwright: `e2e/ux-regression/notes-round2.spec.ts` R2-SAF-01.
- Live, after restarting the audit backend with the purge job on (`trash_retention_days: 30`): `ux-audit/notes-round2/out/p07b.json` and `shots/p07b-trash-retention.png`.
Renumbered from TASK-16189 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16189.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Trash copy now matches the amended ADR-142 policy, and Trash says how long it keeps notes. 6 trash-related test files passed (81 tests). Typecheck: no new diagnostics. Bandit: no Python touched.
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
