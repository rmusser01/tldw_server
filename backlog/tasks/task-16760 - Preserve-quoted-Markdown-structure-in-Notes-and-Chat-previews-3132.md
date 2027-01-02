---
id: TASK-16760
title: Preserve quoted Markdown structure in Notes and Chat previews (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Strip quotation markers before interpreting headings and table dividers, and keep quoted fenced code literal without changing text outside its quote.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Skip quoted title repeats and preserve highlighted note terms
- [x] #2 Render quoted tables as cells and keep literal code, including nested quotes
- [x] #3 Verify consistent output in Notes, Chat and search previews
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend existing bounded plain-text formatter for Markdown blockquotes.
Vitest run --maxWorkers=2 plain-text-preview Markdown.surfaces NotesListPanel.nl07 NotesSidebar NotesDockPanel.stage1 ServerChatRow command-palette-content-providers passed 220 tests. Playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'quoted title|saved Chat keeps the current result|whole characters' passed 4. Shared lint, scoped UI TypeScript, strict frontend TypeScript, strict ratchet and diff checks passed. UI only, Bandit and documentation changes inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recognize blockquote depth before formatting titles and tables, preserve quoted code verbatim, and stop interpreting code when the enclosing quotation ends. Test Notes highlights and saved Chat snippets against the shared formatter.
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
