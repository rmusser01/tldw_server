---
id: TASK-16704
title: Preserve parent menu focus when leaving nested Chat and Notes actions (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Check Escape in the shared MenuButton with a real portaled submenu and keep the parent available for keyboard navigation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Escape from a child returns focus to its parent while the root remains open.
- [x] #2 A subsequent Escape returns to the trigger. Preserve Tab and selection behavior.
- [x] #3 Verify keyboard behavior in Chromium and run frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Nested keyboard behavior belongs to the existing shared MenuButton and Ant menu.
The real Ant submenu regression initially showed aria-expanded=false on the root trigger after one Escape. The test now covers both click and hover opening. From apps/packages/ui, vitest run --maxWorkers=2 a11y/__tests__/MenuButton.test.tsx ConversationMenuButton.test NotesEditorHeader.stage2.touch-layout Sidepanel/Chat/__tests__/Sidebar. chat-notes-color-classes.guard.test.ts passed 155 tests in 8 files. Chrome Playwright fixtures at 320 and 1280 px using the bundled shared MenuButton in click and hover modes passed ArrowRight to JSON, Escape to Export then trigger, Tab to next input, Enter to select once and Space on plain and checkbox rows. Shared hooks lint, strict TS, ratchet, scoped TS, copy lint against origin/dev and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Let Ant return focus to the parent action when Escape leaves a submenu. Stop the same keypress from also dismissing the outer dropdown.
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
