---
id: TASK-16867
title: Align Chat composer, history, launchers and character action sizes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the remaining named control-height findings in Chat and shared greeting controls using the established size scale and accessible touch minimums.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use 28/32/40px control sizes for compact and desktop actions, preserve the radial Send shape and maintain at least 44px touch targets.
- [x] #2 Verify history, context, character retries, greetings, Quick Chat and Notes Dock controls, plus composer density variants and narrow layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies established shared sizes and the 44px touch target. bunx vitest run --maxWorkers=2 SendButton TerminalStackV1 SplitBriefV3 RadialCommandV5 NotesDockButton TutorialLaunchers.integration ServerChatRow ConversationContextPopover CharacterSelect.persona-avatar ChatGreetingPicker chat-notes-color-classes.guard.test.ts passed 186 tests including both catalog retry paths. Chrome Playwright with mocked stores and catalog checked desktop/compact Send, Quick Chat, Notes Dock, history menu, context trigger, greeting and reroll geometry and keyboard actions at 320/375/768/1024/1920 on fine and coarse pointers. Drift scan of 4153 files cleared the eight primary Chat directory findings and four greeting controls. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests and diff checks passed. Removed an unsupported exact option from the tutorial role query, retaining its name match. No Python or documentation changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared sizes for composer variants, character actions, Chat history, context and launchers. Preserve 44px touch targets and radial Send shape.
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
