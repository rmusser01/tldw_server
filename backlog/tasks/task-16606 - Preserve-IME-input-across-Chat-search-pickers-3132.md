---
id: TASK-16606
title: Preserve IME input across Chat search pickers (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Escape and arrow keys used by input methods can dismiss a picker or move focus off the query. Share composition handling across model, character, persona and assistant search.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Composition keys preserve focus, query and open state in the Chat search pickers, including keyCode 229.
- [x] #2 Normal arrows, Tab and Escape still navigate and dismiss. Verify shared Notes and Chat keyboard regressions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reuses the existing composition check and picker focus contract without changing storage, APIs or rollout. All four targeted picker cases failed before the change and passed afterward. bunx vitest run --maxWorkers=2 NotesManagerPage.stage7.wikilinks ChatModelSelectorDropdown CharacterSelect.persona-avatar AssistantSelect.behavior ModelSelect. menu-keyboard useComposerCombobox form.suggestions-combobox Playground.slash-commands.integration chat-notes-color-classes.guard.test.ts passed 217 tests in 15 files. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. Chrome node /private/tmp/work605/browser.cjs passed 10 checks using useSearchablePicker with an Ant Design dropdown and both client styles at 320/375/768/1024/1920px. Simulated composition only, no OS IME. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat search pickers share one keyboard capture handler so composition stays in the query field and normal keys still navigate and dismiss.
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
