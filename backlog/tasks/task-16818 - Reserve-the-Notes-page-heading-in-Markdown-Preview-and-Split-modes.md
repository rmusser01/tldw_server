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
Resolve #5893 with #5895 (TASK-16891). Keep help reachable in Markdown Edit and Split, preserve the wikilink focus handlers and exercise the actual preview renderer alongside the help tests. ADR-142 governs the existing workspace. No new ADR is needed for this integration.
Integrated https://github.com/rmusser01/tldw_server/pull/5895 into https://github.com/rmusser01/tldw_server/pull/5893. In NotesEditorPane.tsx both Markdown wrappers keep the minimum content height and wikilink handlers. The stage 2 suite uses the real preview renderer with the help tests. All 89 tests across seven focused Vitest suites passed. Both Chromium smoke tests passed at 320 and 1440 px with mocked APIs, including keyboard focus and draft preservation. Lint, strict checks and git diff --check passed. Scoped Bandit found no Python lines or issues.
Follow-up on #5893 and #5895 while reconciling #5890. CI job 156051625760 reported 11 missing English extension messages for the new Markdown help. Sync the Notes labels and run the catalog checks on each integration. No new ADR is required.
Generated the 11 missing notesSearch_markdownHelp messages from the English source catalog using the extension sync script. Reproduced the failure in check-chat-notes-copy.test.mjs before the fix. All 24 checks now pass on #5893 alone and with the proposed #5890 integration. The copy checks against dev passed. Bandit found no Python in the JSON change.
Resolve the remaining #5893 frontend failure while integrating #3480. The Chat and Notes control guard flags the help button radius introduced by #5895. Use the established control radius and check the editor modes. No new ADR.
Reproduced the guard failure at NotesMarkdownHelp.tsx:79 and used rounded-lg on the trigger per the shared controls. Verified 26 Chat/Notes guard tests, 5 editor-mode tests, 24 English copy tests and ESLint. Bandit found no Python in this UI change. #5893 is the prerequisite for #3480.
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
