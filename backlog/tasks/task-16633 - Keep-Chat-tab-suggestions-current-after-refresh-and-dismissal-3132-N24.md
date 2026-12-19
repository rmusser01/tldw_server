---
id: TASK-16633
title: Keep Chat tab suggestions current after refresh and dismissal (#3132 N24)
status: Done
labels:
- frontend
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Derive extension Chat tab matches from the latest tab data and live query. Keep a delayed browser read from reopening suggestions or replacing newer results and distinguish failure from an empty list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Refresh, query edits, stale replies and dismissal keep the full composer and side panel suggestion data current.
- [x] #2 Announce tab loading and failures without raw exceptions. Preserve refresh focus and static side panel actions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing extension tab query and suggestion count status. Four initial regressions covered stale refresh results, reopening after dismissal, pending options and duplicate refresh buttons. bunx vitest run --maxWorkers=2 ComposerTextarea useComposerCombobox useTabMentions MentionsDropdown composer-menus.active-visibility useComposerInput Playground.slash-commands.integration form.suggestions-combobox PlaygroundForm.openui-mode PlaygroundForm.pinned-fallback chat-notes-color-classes.guard passed 153 tests in 13 files. Local Chromium with real ComposerTextarea, useTabMentions and simulated extension tab reads verified loading, error live-region text, retry focus, keyboard selection, Escape and late completion. Shared lint passed after replacing a mutable render counter with group offsets and lowering both Sidepanel form ceilings by ten lines. Both English catalogs match. Strict and scoped TypeScript, strict ratchet, copy lint and 11 tests and git diff --check passed. No Python changes for Bandit. Browser API was mocked and no screen reader listening was done.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Derive tab suggestions from the latest browser list and current editor query. Keep one focused Refresh control, explain loading and failure, and preserve side panel actions during unavailable tab reads.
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
