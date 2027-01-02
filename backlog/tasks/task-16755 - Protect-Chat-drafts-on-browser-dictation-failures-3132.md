---
id: TASK-16755
title: Protect Chat drafts on browser dictation failures (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Provide localized browser speech recovery in both composers and prevent failed sessions from sending drafts or restarting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Failed sessions cannot submit or restart
- [x] #2 Browser errors show safe recovery guidance in shared Chat
- [x] #3 Verify retry and successful dictation behavior
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Chat dictation lifecycle and shared localized request recovery.
UI Vitest run --maxWorkers=2 useSpeechRecognition.test useComposerVoiceChat.test usePlaygroundVoiceChat. server-error-message.test useServerDictation. useDictationStrategy.test FlashcardStudyAssistantPanel passed 103 tests. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 21. Shared lint, scoped UI and strict frontend TypeScript, strict ratchet and diff checks passed. Playwright Chromium fixture with simulated SpeechRecognition confirmed permission guidance, preserved draft and one successful retry in both composer configurations with auto-submit enabled. Physical microphone and native screen reader untested. Frontend only, Bandit and documentation changes inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Detach recognition callbacks on failure, prevent empty and failed sessions from sending drafts, and show localized recovery without browser diagnostics.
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
