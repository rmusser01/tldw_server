---
id: TASK-16689
title: Use shared slash suggestions in Research Workspace Chat (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connect the workspace Chat textarea to its slash command list and keep editing, selection and dismissal consistent with Chat and Notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose a named listbox, active option and result count with focus in the workspace composer.
- [x] #2 Use shared navigation, protect composition and modified keys, and close stale suggestions on blur or dismissal.
- [x] #3 Verify keyboard and pointer insertion, draft safety and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing composer controls without changing the workspace API or storage. Both new regression tests failed before implementation. From apps/packages/ui, bunx vitest run --maxWorkers=2 ChatPane.stage1 ChatPane.stage2 ChatPane.stage3 ChatPane.checkpoint SlashCommandMenu useComposerCombobox chat-notes-color-classes.guard passed 168 tests and bunx vitest run --maxWorkers=2 ChatPane.stage4 ChatPane.stage5 ChatPane.virtualization ChatPane.input-availability SuggestionCountStatus form.suggestions-combobox passed 13. Playwright Chromium at 390px with the isolated SimpleChatInput and fixture commands verified result count, active option, wrapping, Tab, Escape, pointer selection, retained focus and explicit send. Shared hooks passed 7024 files, scoped and project strict TS passed and strict ratchet passed 30 files. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared Chat slash command menu and suggestion hooks to keep the active option connected to the workspace draft, guard composition, and clear the menu on blur or dismissal.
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
