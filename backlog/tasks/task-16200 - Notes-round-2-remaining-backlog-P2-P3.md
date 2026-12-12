---
id: TASK-16200
title: Notes round 2 remaining backlog (P2/P3)
status: To Do
labels:
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The remaining round-2 findings with decision: none, after Phase 2. Source of truth: `Docs/Design/2026-12-11-notes-ux-review-round2.issues.json`, ranked in the report's "Improvements shipped" section.
- P2: R2-ORG-04 (Smart Rule save failure discards edits), R2-WRI-06 (Escape ejects focus), R2-TSK-03 (task jargon), R2-SAF-03 (positional diff), R2-ORG-05 (search arrow keys), R2-ORG-01 (Inbox as scope, M), R2-LNK-03 (caret-anchored suggestions, M), R2-LNK-04 (graph default focus, M), R2-TSK-04 (task form, M), R2-XS-02 (dock parity, M).
- P3: R2-WRI-05, R2-WRI-08, R2-SAF-04, R2-SAF-05, R2-TSK-05, R2-VIS-04, R2-VIS-05.
- Owner decisions, not in scope until decided: R2-ORG-02, R2-ORG-03, R2-WRI-03, R2-TSK-06.

ADR check: per item.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each item is either shipped with its finding ID in the commit, or split into its own task
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- R2-ORG-04 (Smart Rule save failure):
  - `updateMoodboardRules` resolves true only once saved, and `NotesCollectionControls` closes the form only then.
  - New NotesSidebar.collection-view test: it was red (the form closed) and is now green. Collection tests: 11/11. Typecheck: no new diagnostics.
  - Live (`out/p14.json`): a stale-version save returns 409, the "Could not update collection rules" toast shows, and the form stays open with the query kept.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
