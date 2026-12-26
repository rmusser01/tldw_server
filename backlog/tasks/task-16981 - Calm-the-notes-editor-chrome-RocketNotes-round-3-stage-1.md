---
id: TASK-16981
title: Calm the /notes editor chrome (RocketNotes round 3, stage 1)
status: Done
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
- [x] #1 The Inspector auto-opens only at 1280 px and wider; a stored choice still wins (RN-MOB-01)
- [x] #2 On /notes the command palette lists New note first and its placeholder reads 'Search notes, chats and commands…' (RN-CMD-01)
- [x] #3 Preview checkboxes toggle their own source line and task tokens render as text (RN-TSK-01)
- [x] #4 Generate title shows only for untitled notes, tag chips drop library counts, the shortcuts icon hides below 640 px (RN-WRI-04)
- [x] #5 Save stays visible and clickable at every width; Save & new lives in the overflow menu (RN-WRI-03)
- [x] #6 The title is a borderless heading, the body is unboxed with a left focus bar, and the header heading is screen-reader only (RN-VIS-01, RN-WRI-02)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification: each task test-first with RED/GREEN evidence and a spec+quality review (fix rounds on T2, T3). Stage gates on 51f0036e44c: Chat/Notes copy lint exit 0, shared-UI ESLint (check-shared-hooks.mjs) exit 0, import-cycle ratchet exit 0, tsc shows only the 69 pre-existing test-file errors. Bandit: not applicable (frontend TypeScript only). Docs: none needed beyond the round-3 report and plan. Known skip: live browser UAT at 390/1024/1440 px runs in the plan's Task 16 (incl. shortcuts icon hidden below 640 px and focus-bar contrast). Deferred review minors are listed in the SDD ledger for the final review.
Renumbered from TASK-16921, which collided with open PRs; this branch's commit subjects were reworded to TASK-16981.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stage 1 of the round-3 /notes remediation. The Inspector auto-opens only at 1280 px and wider. On /notes, ⌘K leads with New note and says it searches notes and chats. Preview checkboxes tick their own Markdown line through the same rules as the checklist panel; a dirty note follows its unsaved Markdown, and boxes a click cannot change are disabled and named. Task tokens read as text. Generate title shows only for untitled notes, tag chips are plain, the shortcuts icon hides on phones. Save stays at every width and Save & new moved into the ⋯ menu. The title is a borderless heading and the body an unboxed page with a left focus bar.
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
