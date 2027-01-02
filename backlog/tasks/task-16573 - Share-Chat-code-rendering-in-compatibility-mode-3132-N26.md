---
id: TASK-16573
title: Share Chat code rendering in compatibility mode (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Compatibility markdown skips the shared inline treatment and fenced code controls. Keep rich HTML formatting while rendering code consistently across Chat and compact surfaces.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared inline styles and code block variants, preserving code text, language, indentation and artifact options.
- [x] #2 Cover mixed blocks, updates, rich content and copy controls with regression tests and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared code renderer and existing sanitized compatibility output. Four new component cases failed before implementation. bunx vitest run --maxWorkers=2 TableBlock Markdown.surfaces Markdown.mermaid chat-rich-text.test Message.heading-offset wikilinks.markdown-render MarkdownPreview Markdown.inline Markdown.heading Markdown.code GeneratedAnswerCard render-purity.behavior ArtifactOriginAnchors plain-text-preview chat-notes-color-classes.guard.test.ts passed 218 tests. Playwright Chrome node /private/tmp/md573/code.cjs and node /private/tmp/md573/browser.cjs passed 48 code and 108 table cases across both modes and six widths from 320 to 1440px including exact keyboard copying. Used bundled components with fixture stores and a stub clipboard, no live backend. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
Review of #5893 reproduced three cases where Chat replaced literal spoiler text inside quoted, indented list and streaming code. Trace delimiters by source position in a lexer-only copy so code stays intact. Preserve repeated markers in prose and user-entered private-use characters. Match the KaTeX tokenizer return annotation to Marked. All 306 checks in 28 Markdown, clipboard and rendering suites passed, plus scoped strict TypeScript and shared UI lint. No new ADR. Bandit does not scan TypeScript.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Compatibility messages now share inline code styling and plain, compact, GitHub and default code blocks. Markdown lexer tokens protect source text from spoiler transforms, including streaming tilde fences. Rich preformatted HTML retains its formatting.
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
