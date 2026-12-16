---
id: TASK-16572
title: Share responsive Markdown tables in Chat compatibility mode (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Compatibility mode displays sanitized HTML tables outside TableBlock, losing narrow reflow, keyboard scrolling and CSV controls. Reuse the shared renderer while preserving rich content.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render compatibility Markdown tables with the same TableBlock, labeled cells, scroll region and export controls while preserving surrounding content, links, images, spoilers and math.
- [x] #2 Verify updates, multiple tables and artifact opt-out with regression tests, plus keyboard and narrow and wide layout in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared table renderer and existing sanitized compatibility output. Three new tests failed before the change. bunx vitest run --maxWorkers=2 TableBlock Markdown.surfaces Markdown.mermaid chat-rich-text.test Message.heading-offset wikilinks.markdown-render MarkdownPreview Markdown.inline Markdown.heading Markdown.code GeneratedAnswerCard render-purity.behavior ArtifactOriginAnchors plain-text-preview chat-notes-color-classes.guard.test.ts passed 213 tests. Playwright Chrome node /private/tmp/md572/browser.cjs passed 108 layout cases in both modes across six widths from 320 to 1440px, with keyboard focus, link and CSV checks. Used bundled components with fixture stores and a stub clipboard, no live backend. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat compatibility tables use shared narrow labels, scroll regions and CSV controls. Sanitized rich content stays in context as messages update.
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
