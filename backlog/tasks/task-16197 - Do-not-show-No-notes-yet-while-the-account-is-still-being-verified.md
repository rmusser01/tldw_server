---
id: TASK-16197
title: Do not show No notes yet while the account is still being verified
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-ORG-06 (P2, new in Phase 2). While owner verification is in flight, the sidebar shows "NOTES 0 TOTAL" and the "Getting started / No notes yet" card to a user with 600+ notes. Seen in `ux-audit/notes-round2/shots/p04c-dark-tasks-error.png` and `p07c-open-in-notes-save-after.png`.

ADR check: none.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The list shows a loading state until the first fetch for the verified owner settles
- [x] #2 The Getting started card appears only after a successful empty fetch
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Root cause: the list query is `enabled: isOnline && authorityScope !== null`. While the owner is being verified, `authorityScope` is null, the query hasn't started, and `isFetching` is false. The panel therefore fell through to the "empty" surface.
- Live before (`out/p11.json`): 300 ms after loading `/notes?view=tasks`, "No notes yet" showed with 0 list requests.
- Fix (`useNotesListManagement.tsx`): the hook reports `isFetching` as true while online with no verified owner. Offline is untouched: it is gated on `isOnline`, and offline has its own surface.
- Tests:
  - first-run-layout: new R2-ORG-06 test (owner pending: loading shown, no "No notes yet"). Red against the committed hook.
  - stage48 first-time-ux only ever saw "No notes yet" because its owner never resolved, so it read the false empty state. It now mocks a verified owner, so the empty state follows a real empty fetch.
- Checks: 28 list, empty-state and authority test files passed (409 tests). Typecheck: no new diagnostics.
- Live after (`out/p11b.json`): at 300 ms the list shows loading with no "No notes yet", then the list loads.
- Not re-checked live on the empty corpus (8011 was not running). The empty-after-fetch path is covered by first-run-layout NO-02/NO-04 and stage48.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The notes list shows loading, not "No notes yet", while the account is still being verified. Bandit: no Python touched.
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
