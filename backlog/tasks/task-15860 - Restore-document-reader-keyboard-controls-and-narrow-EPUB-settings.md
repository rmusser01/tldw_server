---
id: TASK-15860
title: Restore document reader keyboard controls and narrow EPUB settings
status: Done
labels:
- webui
- accessibility
- document-workspace
references:
- https://github.com/rmusser01/tldw_server/pull/3837
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve audit findings TASK-15723.235 and TASK-15723.237 for document tab focus and reading settings in the WebUI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keyboard and pointer selection and closing preserve the intended document and focus, including on the final close.
- [x] #2 At 390px, 767px and 768px EPUB settings adjust reading preferences and restore keyboard focus. PDFs retain zoom and view controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Local reader interaction fixes use the existing tab store and EPUB preferences. Plan: characterize tab navigation and closing, expose the existing settings panel, then verify in the authenticated reader.
Six regression cases failed on dev for the expected focus, close names and unavailable settings. All 197 reader component, hook and store tests now pass across 35 files, including 390px, 767px and 768px. Touched TSX and browser test pass scoped ESLint. Browser fixture verification is in progress. Bandit cannot parse TSX; Python scope is empty.
Authenticated Chromium on the disposable live-tier API ingested actual sample.epub and sample.pdf through media/add and opened both from the library. At 390px and 767px, font and colors changed inside the EPUB iframe; at 768px, settings persisted. Narrow PDF canvas zoom and view choices, native tab selection and focus after both closes passed. Bandit does not support these TSX files. No backend code or documentation contracts changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keyboard navigation now moves selection and focus together. Closing waits for the document to leave the store, then focuses the remaining active tab or the workspace Open document button. Reusing the existing EPUB settings at all widths restores keyboard access to typography and theme. Verified with 197 Vitest tests, the authenticated Chromium workflow and scoped ESLint.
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
