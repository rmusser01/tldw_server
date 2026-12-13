---
id: TASK-16403
title: Keep notes the Rich bridge cannot round-trip in Markdown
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
Finding R2-WRI-01 (P0) in the round-2 /notes review. One keystroke in Rich mode re-serializes the whole note through `wysiwygHtmlToMarkdown`. That splits table rows apart, inserts blank lines into code fences and strips trailing spaces inside them, turns hard line breaks into paragraphs and re-indents nested lists. This breaks ADR-031 lossless Markdown and ADR-142 consequence 4. Until the converter round-trips those constructs, such notes must stay in Markdown.

ADR check: enforces ADR-031 and ADR-142 consequence 4; no ADR change. Fixing the converter is the ADR-142 Horizon 2 gate and is left to Horizon 1 of the round-2 plan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Choosing Rich for a note whose Markdown the bridge cannot reproduce keeps the Markdown editor and says why
- [x] #2 A note that was in Rich mode when it loaded falls back to Markdown on the same rule
- [x] #3 Notes the bridge reproduces still open in Rich; existing WYSIWYG typing tests stay green
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `richEditKeepsMarkdown(md)` in `notes-manager-utils.ts` returns true when `wysiwygHtmlToMarkdown(markdownToWysiwygHtml(md))` reproduces the trimmed Markdown.
- An effect in `NotesManagerPage.tsx` leaves Rich (via `exitWysiwygMode`, which restores the untouched Markdown) and shows an info message whenever Rich is active, the Rich session is clean and the note fails the check. A dirty Rich session is never interrupted.
- Tests: 4 unit cases in `notes-manager-utils.wysiwyg-dom.test.ts` and a page test in `NotesManagerPage.wysiwyg-typing.test.tsx`; red before the change, green after.
- Live: `ux-audit/notes-round2/specs/08b-lossless-after.spec.ts`. The table/code note stays in Markdown with the message, and a one-character edit saves byte-identical except for the character. Before the change (`08-lossless.spec.ts`), the same edit produced 6 corrupted hunks.
- Follow-up found by the full Notes gate at the end of Phase 2. The byte-exact compare also rejected every built-in template and any note with text directly under a heading, because the bridge adds a blank line after headings and drops a single trailing space ("- " becomes "-"). That locked ordinary notes out of Rich, and `NotesManagerPage.stage38` and `stage40` failed.
  - Both sides are now compared after forgiving only those two changes, outside code fences.
  - Two or more trailing spaces (a hard break) and fence contents still count as changes.
  - New unit cases: text under a heading, each NOTE_TEMPLATES entry, and a fence with a trailing space. They were red before the fix.
  - Live: a `## Evidence\n- first point` note opens in Rich with no toast (`ux-audit/notes-round2/out/p08c.json`). The table note still stays in Markdown (e2e R2-WRI-01).
Renumbered from TASK-16185 on 2026-12-13: a task on dev took that id first. Commits made before then cite TASK-16185.
Review on df9a6eda59 reproduced five losses with tab or four-space indentation. Preserve meaningful leading whitespace and refuse Rich conversion for indented code. All 502 changed UI cases passed, including the added round-trip checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rich mode is now refused for notes it would rewrite. The Notes + NotesDock Vitest suite is green, and typecheck shows the same 32 pre-existing diagnostics with none in touched files. Bandit: no Python touched. Known limit: such notes cannot be edited in Rich until the converter handles tables, code fences and hard breaks.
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
