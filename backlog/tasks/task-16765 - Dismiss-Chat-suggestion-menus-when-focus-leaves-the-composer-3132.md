---
id: TASK-16765
title: Dismiss Chat suggestion menus when focus leaves the composer (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent slash and tab mention lists from covering Chat after focus moves away. Keep the full-page Refresh and Close buttons reachable and preserve the draft.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both composers dismiss slash and tab suggestions on focus exit without editing the message or stealing focus.
- [x] #2 Keep pointer selection and full-page tab mention controls working.
- [x] #3 Verify both packaged views, keyboard behavior and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend the existing composer suggestion focus behavior without changing how messages or tabs are stored.
Three packaged cases reproduced stale suggestion references before the fix. Vitest (Playground.slash-commands.integration form.suggestions-combobox useSlashCommands useComposerCombobox useTabMentions SlashCommandMenu ComposerTextarea.idle-collapse ComposerTextarea.note-mentions chat-notes-color-classes.guard) passed 120 tests. Reran 18 affected tests after type cleanup. Shared hooks, scoped UI TypeScript, strict TypeScript and ratchet passed. Chromium WebUI passed 2 cases. Production Chrome extension Playwright test tests/e2e/chat-tab-suggestions.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed 7 cases. After rebuilding, one light-mode history setup timed out before the focus checks, then all 7 passed on the same build. No Python changes for Bandit. Native speech remains a manual check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat dismisses slash and tab suggestions after focus leaves the picker, preserving the draft and destination focus. Refresh and Close stay reachable and switching browser tabs preserves the picker.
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
