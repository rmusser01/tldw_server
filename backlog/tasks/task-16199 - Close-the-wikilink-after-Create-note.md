---
id: TASK-16199
title: Close the wikilink after + Create note
status: To Do
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-LNK-05 (P3, new in Phase 2, pre-existing). "+ Create note" creates the note but leaves the typed `[[Title` unclosed in the source, in both Markdown and Rich modes.

ADR check: ADR-031 lossless Markdown. Only the active query is replaced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After + Create note the source contains [[Title]]
- [ ] #2 Choosing an existing suggestion is unchanged
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
