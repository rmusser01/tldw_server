---
id: TASK-16452
title: Make the Rich converter round-trip tables, code fences and hard breaks
status: To Do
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
- [ ] #1 A corpus test round-trips GFM tables, fenced code (blank lines and trailing spaces inside fences), hard line breaks and nested lists byte-for-byte through markdownToWysiwygHtml then wysiwygHtmlToMarkdown
- [ ] #2 richEditKeepsMarkdown accepts each construct only once the corpus passes for it; notes with constructs that still fail keep the Markdown fallback and its message
- [ ] #3 A one-character Rich edit to the audit's table-and-code note changes only that character in the saved Markdown (the 08-lossless check from the review)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
