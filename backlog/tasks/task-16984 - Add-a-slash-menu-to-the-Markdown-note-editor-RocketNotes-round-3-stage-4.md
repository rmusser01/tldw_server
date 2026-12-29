---
id: TASK-16984
title: Add a slash menu to the Markdown note editor (RocketNotes round 3, stage 4)
status: Done
labels:
- notes
- ux
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 4 of Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md (spec: Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md). Fixes RN-WRI-01. ADR required: no (Markdown mode only; Rich-mode slash commands stay out of scope behind the ADR-031 round-trip guard).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Typing / at the start of a line in Markdown mode opens an 'Insert block' list (headings, lists, checklist, quote, code block, divider, link to note) that filters as you type and inserts Markdown at the caret (RN-WRI-01)
- [x] #2 Arrow keys, Enter/Tab and Escape behave like the wikilink list; after Escape, Enter is not hijacked; 'Link to note' hands off to the wikilink list; Rich mode opens nothing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification: Task 13 test-first (RED: 3 of 4 page tests fail without the slash menu), opus task review, then a pre-review fix (live count announces blocks, not notes) and one fix round (root fix in getActiveWikilinkQuery so a [[ starting at the caret no longer counts, plus a guard so the slash and wikilink lists never open together; Link-to-note test now proves the wikilink list opens; Code block mid-line keeps the fence closed). Notes Dock tests (other caller of the wikilink query) 79/79. Stage gates on 68f8956cea4: copy lint 0, shared-UI ESLint 0, import-cycle ratchet 0. Bandit: not applicable (frontend TypeScript only). Known skips: Rich mode and callouts stay out of scope (ADR-031 round-trip guard); a manual screen-reader check of the slash list's live count runs in the plan's Task 16 live UAT. Deferred review minors are in the SDD ledger for the final review.
Renumbered from TASK-16938, which collided with open PRs; this branch's commit subjects were reworded to TASK-16984.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stage 4 of the round-3 /notes remediation. In Markdown mode, typing / at the start of a line opens an 'Insert block' list (headings, bulleted and numbered lists, checklist, quote, code block, divider, link to note) that filters as you type and inserts Markdown at the caret. It follows the wikilink list's keys (arrows wrap, Enter/Tab apply, Escape dismisses until the query changes), hands 'Link to note' to the wikilink list, never opens alongside it, and announces its results as blocks.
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
