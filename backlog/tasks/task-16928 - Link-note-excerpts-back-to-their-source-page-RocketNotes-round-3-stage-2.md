---
id: TASK-16928
title: Link note excerpts back to their source page (RocketNotes round 3, stage 2)
status: In Progress
labels:
- notes
- ux
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 2 of Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md (spec: Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md). Fixes RN-SRC-01 and the owner's Save to Notes decision: 'keep making a new note each time, option to select an existing one'. ADR required: no (no new architecture; ADR-031 Markdown storage kept).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A new excerpt note quotes the passage and links to its page or EPUB location in the Document Workspace, and opening that link jumps there (RN-SRC-01)
- [ ] #2 Save to Notes still creates a new note by default; 'Add excerpt to existing note…' appends the excerpt to a chosen note with a version check (owner decision 2)
- [ ] #3 The document's note history shows the page and an Open source link for each excerpt
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
