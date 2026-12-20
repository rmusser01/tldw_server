---
id: TASK-16921
title: Calm the /notes editor chrome (RocketNotes round 3, stage 1)
status: In Progress
labels:
- notes
- ux
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 1 of Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md (spec: Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md). Fixes RN-MOB-01, RN-CMD-01, RN-TSK-01, RN-WRI-04, RN-WRI-03, RN-VIS-01 and RN-WRI-02. ADR required: no (ADR-142's zero-click blank draft and Inspector contracts are kept; no new architecture).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The Inspector auto-opens only at 1280 px and wider; a stored choice still wins (RN-MOB-01)
- [ ] #2 On /notes the command palette lists New note first and its placeholder reads 'Search notes, chats and commands…' (RN-CMD-01)
- [ ] #3 Preview checkboxes toggle their own source line and task tokens render as text (RN-TSK-01)
- [ ] #4 Generate title shows only for untitled notes, tag chips drop library counts, the shortcuts icon hides below 640 px (RN-WRI-04)
- [ ] #5 Save stays visible and clickable at every width; Save & new lives in the overflow menu (RN-WRI-03)
- [ ] #6 The title is a borderless heading, the body is unboxed with a left focus bar, and the header heading is screen-reader only (RN-VIS-01, RN-WRI-02)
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
