---
id: TASK-15860
title: Restore document reader keyboard controls and narrow EPUB settings
status: In Progress
labels:
- webui
- accessibility
- document-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve audit findings TASK-15723.235 and TASK-15723.237 for document tab focus and reading settings in the WebUI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Keyboard and pointer selection and closing preserve the intended document and focus, including on the final close.
- [ ] #2 At 390px, 767px and 768px EPUB settings adjust reading preferences and restore keyboard focus. PDFs retain zoom and view controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Local reader interaction fixes use the existing tab store and EPUB preferences. Plan: characterize tab navigation and closing, expose the existing settings panel, then verify in the authenticated reader.
Six regression cases failed on dev for the expected focus, close names and unavailable settings. All 197 reader component, hook and store tests now pass across 35 files, including 390px, 767px and 768px. Touched TSX and browser test pass scoped ESLint. Browser fixture verification is in progress. Bandit cannot parse TSX; Python scope is empty.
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
