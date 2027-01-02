---
id: TASK-16890
title: Use plain Chat context and insights labels and lint their locale keys (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The context dialog includes a runtime identifier, a fixed default that varies by model and an unnamed numeric input. The insights button still calls the chat a session. Align the composer and dialog and extend copy checks to missed Chat and Notes labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Name the context limit input, connect its explanation, and use one plain title in the composer, settings and dialog. Use Chat insights and Search & Context consistently.
- [x] #2 Cover source keys for model settings, Quick Chat, Notes Dock and side panel Chat in copy lint and verify changes with regression tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing glossary, accessible naming and copy gate. bunx vitest run --maxWorkers=2 PlaygroundContextWindowModal PlaygroundModalFooters SessionInsightsPanel TokenProgressBar useComposerTokens useContextWindow saved-question-retry CurrentChatModelSettings.conversation-prompt PlaygroundForm.signals.guard chat-notes-color-classes.guard.test.ts passed 167 tests after 5 initial failures. The jsdom visibility assertion failed with expect(element).toBeVisible() while Ant stayed in ant-zoom-appear, including waitFor and motion false. As in RolePlaySetupDrawer and CompactionPreviewModal, tests check dialog names. Verified animated visibility, input name and description, preservation of 4096 through opening Chat insights and Escape, and width in Chrome with fixture props at 320, 375, 768, 1024 and 1920 px. No live server. Verified 8 English mirror entries. Copy lint and 6 tests (new coverage reproduced a miss before the fix), strict and scoped TypeScript, strict ratchet, shared hooks and diff checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Named the context input and linked its help, removed internal parameter names and the fixed default, aligned Chat insights and Search & Context labels and expanded CI copy lint coverage for shared settings, Notes Dock, Quick Chat and side panel Chat.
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
