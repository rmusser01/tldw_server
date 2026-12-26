---
id: TASK-16982
title: Link note excerpts back to their source page (RocketNotes round 3, stage 2)
status: Done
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
- [x] #1 A new excerpt note quotes the passage and links to its page or EPUB location in the Document Workspace, and opening that link jumps there (RN-SRC-01)
- [x] #2 Save to Notes still creates a new note by default; 'Add excerpt to existing note…' appends the excerpt to a chosen note with a version check (owner decision 2)
- [x] #3 The document's note history shows the page and an Open source link for each excerpt
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification: each task test-first with RED/GREEN evidence and a spec+quality review (pre-review fix on T7; gate fix round on T8). Stage gates on 635b8a817d3: copy lint exit 0, shared-UI ESLint 0 failures, import-cycle ratchet 0 failures. Bandit: not applicable (frontend TypeScript only). Known skip: live browser UAT runs in the plan's Task 16 (PDF cold-open page scroll, EPUB range CFI from a cold link, real antd Select in the add-to-note modal, leaving /notes via a source link keeps the draft). Existing excerpt notes keep their plain-text citation (no migration). Deferred review minors are in the SDD ledger for the final review.
Renumbered from TASK-16928, which collided with open PRs; this branch's commit subjects were reworded to TASK-16982.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stage 2 of the round-3 /notes remediation. A new excerpt note quotes the passage and links to its PDF page or EPUB location; the link opens the Document Workspace there, ahead of saved reading progress, and the Preview follows app links in-app. Save to Notes still makes a new note by default; 'Add excerpt to existing note…' appends the excerpt to a chosen note with a version check and one retry on conflict. A note's knowledge sources show their page and an Open source link.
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
