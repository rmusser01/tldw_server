---
id: TASK-16838
title: Use the shared Chat menu for More attachments
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N24, make the WebUI composer attachment menu match the keyboard behavior of the neighboring Send menu.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose a named menu with linked trigger, keyboard entry, arrows, Escape and Tab focus return.
- [x] #2 Document upload, prompt insertion, recipe creation and context management remain available in their existing modes and run once.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses MenuButton with support for the existing root class. bunx vitest run --maxWorkers=2 PlaygroundSendControl composer-one-name-one-home Playground.horizon0c-layout-a11y composer-toolbar-size-tokens character-picker-surface MenuButton Playground.slash-commands.integration passed 76 tests. Mounted Chrome at 320 and 1024 verified Enter, arrows, Escape, Tab and all four actions. Playwright test e2e/workflows/single-text-recipes.spec.ts --project=chromium --workers=1 --timeout=120000 -g 'covers all starters|offline mobile recipe' passed both workflows on isolated rerun after initial Chat load timeouts. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and five tests, diff checks passed. Bandit found no Python in touched paths.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
More attachments now uses the same accessible menu as Send. Keyboard users can choose actions, dismiss the menu or tab onward. Prompt and recipe workflows use the new menu semantics.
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
