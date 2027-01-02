---
id: TASK-16625
title: Use Temporary chat consistently in Chat confirmations and recovery copy (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The English labels and discard warnings still call Temporary chat a temporary conversation or temporary mode. Keep clearing and local persistence consequences explicit and guard the shared terminology in CI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 WebUI, side panel and English catalog mirrors use Temporary chat for starting, leaving and discarding chats. Preserve device and server persistence warnings.
- [x] #2 Copy lint detects conflicting temporary chat names in primary copy, with regression tests and browser verification of cancellation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing persistence copy, confirmation keys and lint. Four hook cases and the new copy test failed before implementation. bunx vitest run --maxWorkers=2 usePlaygroundPersistence usePersistenceMode persistence-locale-copy native-character-preflight useClearChat start-saved-chat chat-draft-transition chat-notes-color-classes.guard.test.ts passed 146 tests. bunx vitest run --maxWorkers=2 native-regeneration-feedback roleplay-resume-send character-model-selection.integration form.tracked-selection passed 139. WebUI ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'Temporary chat discard' --retries=0 passed 1 with synthetic messages. Verified cancellation preserved the draft, messages and Temporary chat status. Copy lint --all and against origin/dev, 11 copy tests, shared lint, strict and scoped TypeScript, strict ratchet and diff checks passed. English only. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use Temporary chat in Chat confirmations and character recovery. Share WebUI and side panel fallback copy explaining local retention and server history. Check English mirrors and guard conflicting names in CI.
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
