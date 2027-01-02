---
id: TASK-16762
title: Explain Chat conversation settings failures without exposing request details
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Map recovery reads, settings saves and follow-up verification failures to localized guidance while preserving staged edits and retry semantics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Hide runtime codes and arbitrary server details in Chat conversation settings.
- [x] #2 Distinguish review failures and already applied settings from unconfirmed changes.
- [x] #3 Verify recovery and retry behavior with regression tests and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing request classification and translation keys without changing save or retry behavior.
Three regression cases failed before the fix. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=2 ConversationTab server-error-message chat-notes-color-classes.guard useChatSettingsRecord passed 147 tests. node scripts/check-chat-notes-copy.mjs --all --check-mirrors and node --test scripts/check-chat-notes-copy.test.mjs passed (21 tests). Shared hooks lint, strict TS, strict ratchet, scoped UI tsc and git diff --check passed. Playwright in Chromium with real ConversationTab and Ant Design plus stub services at 360 and 1200px verified scope-change alert, retained tag and Enter retry. No Python changes in this task, so Bandit is inapplicable. No new blockers.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat settings now explain review, save and refresh failures through the shared request helper. Recovery copy reflects whether edits were staged or already applied. Tests cover wrapped scope changes and retry without resending confirmed settings.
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
