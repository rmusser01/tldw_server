---
id: TASK-16764
title: Preserve Chat drafts when Escape dismisses slash suggestions (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both Chat composers remove the slash and indentation on Escape. Dismiss suggestions independently of draft edits and restore suggestions on the next edit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Escape keeps draft, focus and selection while clearing suggestion accessibility attributes.
- [x] #2 Suggestions return after editing and keyboard selection remains available.
- [x] #3 Verify full-page and side-panel behavior and shared frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Share the existing slash suggestion state between both Chat composers and keep command submission independent.
Both initial composer tests reproduced draft loss. The V5 trigger also needed to reopen a dismissed menu without appending a slash. The WebUI fixture now seeds a verified test connection. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=2 Playground.slash-commands.integration form.suggestions-combobox useSlashCommands useComposerCombobox SlashCommandMenu ComposerTextarea.idle-collapse ComposerTextarea.note-mentions chat-notes-color-classes.guard passed 107 tests. Packaged extension bun run build:chrome:prod and Playwright tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed all 6 tests including selection and focus in both themes and surfaces. WebUI Playwright e2e/smoke/composer-v5-palette-trigger.spec.ts --project=chromium passed 1 test. ESLint, shared hooks, strict TS, strict ratchet (37 files), scoped UI tsc and diff checks passed. Tightened both composer file and function limits. No Python changes for Bandit. Native speech remains a separate manual check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Escape dismisses slash suggestions without changing the draft or selection. Both composers use shared filtering and keyboard handling. Edits or an explicit palette action restore suggestions, and refreshed results preserve the highlighted command by ID.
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
