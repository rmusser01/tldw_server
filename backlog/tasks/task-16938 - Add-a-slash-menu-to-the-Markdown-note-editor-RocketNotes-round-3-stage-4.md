---
id: TASK-16938
title: Add a slash menu to the Markdown note editor (RocketNotes round 3, stage 4)
status: In Progress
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
- [ ] #1 Typing / at the start of a line in Markdown mode opens an 'Insert block' list (headings, lists, checklist, quote, code block, divider, link to note) that filters as you type and inserts Markdown at the caret (RN-WRI-01)
- [ ] #2 Arrow keys, Enter/Tab and Escape behave like the wikilink list; after Escape, Enter is not hijacked; 'Link to note' hands off to the wikilink list; Rich mode opens nothing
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
