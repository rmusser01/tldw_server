---
id: TASK-16818
title: Reserve the Notes page heading in Markdown Preview and Split modes
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent document headings from competing with the Notes page h1 while keeping the shared renderer and authored Markdown. Refs #3132 S6 and N26.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preview and Split expose one page h1 and nest the document outline under it.
- [x] #2 Other Markdown previews keep their current heading levels and deep headings stop at h6.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing Markdown heading offset for the Notes workspace. The real editor test initially rendered H1 instead of H2. Vitest run NotesManagerPage.stage2.editor-modes NotesManagerPage.stage40.advanced-editing-navigation MarkdownPreview.test Markdown.heading-offset Markdown.heading-outline Markdown.surfaces wikilinks.markdown-render passed 63 tests. Playwright Chrome with the Notes preview element and shared renderer verified H1/H2/H3/H6 at 320/390/1280 in safe and compatibility modes. Shared UI lint, strict TS, ratchet, scoped TS and diff checks passed. No Python to scan.
PR #5893 integration. The stage 2 editor case repeatedly exceeded 10 seconds under load, including an isolated run. A temporary probe showed the document-wide button query taking 3.8 seconds and both preview outlines rendering correctly. Load the real Markdown renderer in setup as in the shared transcript tests, render each page in beforeEach, find mode buttons in their named group and check each outline inside its own preview. Preserve the page-wide single H1 assertion and all previous timeouts. All three editor tests passed on Node 20.19.5 and shared UI ESLint passed. Test-only change, no new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reserve H1 for Notes in Preview and Split while retaining original editor content and standalone preview heading levels.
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
