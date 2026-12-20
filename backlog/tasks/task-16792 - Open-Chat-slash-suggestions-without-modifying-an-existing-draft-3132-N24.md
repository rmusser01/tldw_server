---
id: TASK-16792
title: Open Chat slash suggestions without modifying an existing draft (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The V5 slash button appends a slash to ordinary text. That fails the whole-line suggestion match and edits the draft without showing commands.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit opening shows navigable slash suggestions without editing ordinary drafts in both composers. Escape and subsequent typing preserve user control.
- [x] #2 Stage a selected command before existing text without executing it or dropping the draft. Retain typed slash behavior.
- [x] #3 Verify keyboard and pointer selection, focus, accessibility attributes and the frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Keep the existing slash menu, selection handlers and request pipeline. The change is confined to the draft and suggestion interaction.
Before the change the ordinary draft test observed an unexpected write and the trailing slash test observed a closed menu. The command list now owns keyboard navigation while open. In apps/packages/ui, vitest run useComposerCombobox.test.tsx useSlashCommands.test.tsx form.suggestions-combobox.test.tsx ComposerTextarea.idle-collapse.test.tsx ComposerTextarea.note-mentions.test.tsx form.mobile-toolbar.contract.test.ts passed 75 tests. In apps/tldw-frontend, Playwright Chromium --workers=1 --retries=0 e2e/smoke/sidepanel-nextgen-composer.spec.ts -g 'variant preference|mobile sidepanel shows' passed two tests, and e2e/smoke/playground-nextgen-composer.spec.ts -g 'V5 slash suggestions' passed one. The live API development configuration failed owner verification before the fixture reached Chat. The standard Playwright smoke server passed. Shared lint 7036 files, strict tsc, 38-file ratchet, E2E ESLint and full WebUI typecheck passed. No Python changes for Bandit. Native speech pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Open slash suggestions for an existing draft without typing into it. Escape preserves the text. Explicit selection prefixes a command for review, including /new, without running it. Keep typed slash commands and empty input behavior.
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
