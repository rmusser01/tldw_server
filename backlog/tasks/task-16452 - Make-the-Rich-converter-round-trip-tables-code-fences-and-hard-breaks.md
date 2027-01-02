---
id: TASK-16452
title: Make the Rich converter round-trip tables, code fences and hard breaks
status: Done
labels:
- ui
- notes
- ux
- adr
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- Docs/ADR/031-notes-capability-sync-domains.md
- Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up to finding R2-WRI-01 (P0) in the round-2 /notes review, which TASK-16403 only mitigated. The Rich bridge (`markdownToWysiwygHtml` / `wysiwygHtmlToMarkdown` in `notes-manager-utils.ts`) still rewrites tables, fenced code, hard line breaks and nested lists. TASK-16403's guard (`richEditKeepsMarkdown`) keeps any note it cannot reproduce in Markdown, so nothing is lost, but those notes cannot use Rich at all. This is the review's Horizon 1 item and owner decision 5: keep the guard until the converter passes a round-trip corpus test, then lift it construct by construct.

ADR check: enforces ADR-031 lossless Markdown and ADR-142 consequence 4; no ADR change. No `@tiptap/react` migration.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A corpus test round-trips GFM tables, fenced code (blank lines and trailing spaces inside fences), hard line breaks and nested lists byte-for-byte through markdownToWysiwygHtml then wysiwygHtmlToMarkdown
- [x] #2 richEditKeepsMarkdown accepts each construct only once the corpus passes for it; notes with constructs that still fail keep the Markdown fallback and its message
- [x] #3 A one-character Rich edit to the audit's table-and-code note changes only that character in the saved Markdown (the 08-lossless check from the review)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no | Enforces ADR-031 lossless Markdown and ADR-142 consequence 4 inside the existing contentEditable bridge; no @tiptap/react migration.
Approach: markdownToWysiwygHtml now parses blocks (closed fences, GFM tables, headings, lists, multi-line paragraphs) and keeps the bytes the Rich view cannot show as data-md-* attributes, written only when they differ from the default the reverse direction assumes for new content: fence open/close lines, table delimiter row, outer pipes and cell padding, list marker, spacing and relative nest indent, per-line trailing spaces on <br>, blank-line gaps between blocks, and leading/trailing blank lines. Enter copies a paragraph's attributes onto the new paragraph, so wysiwygHtmlToMarkdown ignores a one-line gap between two paragraphs (the source never has one). A pipe or line break typed into a table cell is escaped or turned into a space so the row stays one line.
Still kept in Markdown by richEditKeepsMarkdown: indented code blocks, list continuation lines, upper-case [X]. Toast text updated to name indented code instead of tables/code/line breaks.
Verification (2026-12-16):
- Vitest notes-manager-utils.wysiwyg-dom.test.ts + NotesManagerPage.wysiwyg-typing.test.tsx: 104/104 (45 new round-trip corpus and edit cases; red on dev: 42 of 45 failed).
- Full Notes + NotesDock Vitest: 1964/1965 before the page-test update; the one failure was the old table-refusal page test, replaced by table-opens-in-Rich and indented-code-refused tests (both pass).
- Live Chromium UAT against an isolated backend with the round-2 600-note DB: audit 08 note +1 char, table-cell edit, Enter inside a code fence, paragraph split under a heading, hard-break paragraph, Meeting Notes bullet, and autosave all stored the original bytes plus exactly the typed text; indented-code note refused with the new toast. Enter in a table cell saves as a space (row stays intact); Shift+Enter is a soft break as before.
- Contrast of Rich table/code text 11.9-16.2:1 in light and dark.
- ESLint (project config + suppressions): 0 errors on touched files; 11 pre-existing exhaustive-deps warnings in untouched NotesManagerPage lines.
Type check (tsc, 12 GB heap): 0 errors in touched files; 69 errors all in untouched test files. Bandit: skipped, no Python touched.
PR #5824 review on December 16. Seven regression cases failed before the change. Keep table separators distinct from trailing escapes, preserve empty edge cells and widen code fences when a typed line would close them. This enforces ADR-031 inside the existing bridge. Chromium with the PR converter and a contentEditable element reproduced and verified table header, body, pipe and code edits plus plain edits and hard breaks. All 419 tests in 28 Rich and graph modules passed serially at default timeouts after one graph pagination timeout during the parallel run. ESLint passed on both changed files. Bandit has no Python to inspect in this TypeScript change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rich mode no longer rewrites notes it can show. The bridge now round-trips GFM tables, fenced code (blank lines and trailing spaces inside), soft and hard line breaks, nested lists with 2-space/4-space/tab indents and */+ markers, blank lines between blocks and a final newline byte for byte, carrying the bytes Rich cannot display as data-md-* attributes. The guard is unchanged and now admits these notes automatically; indented code and list continuation lines still stay in Markdown with an updated message. A one-character Rich edit to the audit's table-and-code note changes exactly that character, verified in unit tests and live in Chromium, including autosave.
<!-- SECTION:FINAL_SUMMARY:END -->
