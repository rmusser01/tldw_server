---
id: TASK-16621
title: Keep shared Notes and Chat menus inside their active dialogs (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the mobile drawer focus fix to shared action menus while preserving each client portal and caller overrides.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dropdown menu items stay within the nearest dialog and accept arrow and Escape keyboard navigation.
- [x] #2 Outside dialogs use client popup configuration and honor explicit caller overrides. Verify on both WebUI routes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Ant Design context and shared MenuButton. Red test showed the menu mounted outside the inner dialog. Changed the default resolver and kept explicit overrides. A separate module context failed the client portal test, so the public ConfigProvider context is used consistently. Updated partial Ant mocks to supply that real provider. bunx vitest run --maxWorkers=2 ChatSidebar RagSearchBar NotesListPanel PlaygroundSendControl PlaygroundImageProviderMenu NotesEditorHeader NotesSidebar useNotesKeyboardNavigation MenuButton useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 476 tests in 56 files. bunx vitest run --maxWorkers=2 PlaygroundForm composer-one-name-one-home ChatHeader NotesEditorPane NotesGraphInspector ComposerToolbar Sidepanel/Chat/__tests__/form passed 823 tests in 42 files. WebUI ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 passed 2 tests with synthetic data at 390 and 1440px, including Notes Export, Escape and New menu focus on both routes. Lint, strict and scoped TypeScript, ratchet, copy checks (10 tests), diff checks passed. No Python changes for Bandit. Human listening and participant feedback remain outstanding.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared menus stay in their nearest dialog and use the client portal elsewhere. Removed duplicate popup rules from the workspace New menu and side panel search. Added regressions for nested dialogs, caller overrides and keyboard operation of Notes Export.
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
