---
id: TASK-16672
title: Share Chat timeline Markdown previews and search highlighting (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Graph labels truncate raw Markdown, while the details panel uses separate plain text and generated HTML. Reuse the shared plain preview and Markdown renderer throughout timeline reading and search.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Graph labels use bounded plain previews and the shared caption scale. Assistant reasoning stays out of timeline previews and matches.
- [x] #2 The details panel preserves Markdown semantics, nested headings, disabled external images and a labelled close control.
- [x] #3 Timeline search highlights visible terms in details and reading mode while preserving message actions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Timeline presentation reuses existing shared Markdown, plain previews and search results without changing stored Chat messages. Two failing cases reproduced before the fix. In apps/packages/ui, bunx vitest run --maxWorkers=2 TimelineTranscript.test TimelineToolbar.focus TimelineModal.product-state timeline.search StoredChatTranscript.test chat-model-label.test MarkdownPreview.test Markdown.surfaces Markdown.heading-offset plain-text-preview.test text-highlight.test passed 169 tests in 10 files. Isolated Playwright Chromium at 390 and 1280px with synthetic storage, stubbed translations and CSS excluded verified the Cytoscape node label and 13px caption token through its API, plus level-three headings, marked bold text and excluded reasoning in the details and transcript DOM. Passed node scripts/check-chat-notes-copy.mjs origin/dev, English locale parity for both new keys, scoped tsc -p /private/tmp/work672/tsconfig.json, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat timeline graph labels use plain previews and theme captions. The details panel and reading mode share Markdown and literal search highlights with a bounded pattern. Assistant reasoning is excluded from timeline search and display.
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
