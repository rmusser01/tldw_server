---
id: TASK-16731
title: Give Buddy chats shared transcript navigation and readable failure feedback
  (#3132 N23 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Support message-by-message reading in the Buddy transcript embedded in Chat and prevent raw service diagnostics appearing in the same panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose only visible messages with shared speaker headings, position, and Alt+Arrow navigation.
- [x] #2 Handle polling, empty history, and chat changes without announcing or focusing stale messages.
- [x] #3 Use shared recovery copy for service failures and preserve retry identity, drafts, and read-aloud behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing transcript and request recovery utilities within the Buddy panel. No API or persistence changes.
Six regressions reproduced first. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 BuddyInteraction.test.tsx IndependentBuddyHost.test.tsx IndependentBuddyHost.poll-gating.test.tsx QuickChatTranscript.test.tsx StoredChatTranscript.test.tsx PlaygroundSelectionSideChat.reading.test.tsx WorkspaceChatPanel.test.tsx chat-notes-color-classes.guard.test.ts passed 189/189. Playwright Chrome 360px with the real component and mocked transport verified both Alt+Arrow directions, heading count and historical model, account-change recovery and retained draft. Both English Buddy catalogs match. Copy lint tests 19/19 and both scans passed, though buddyManagement is outside the current lint scope. Shared hooks lint, strict project and ratchet, scoped UI tsc and git diff --check passed. Native screen reader listening remains outstanding. No Python touched for Bandit. No documentation change required.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Apply the shared message log and article headings to Buddy chats without scrolling on refresh. Filter system messages before counting, keep the saved model and suppress raw service errors while preserving drafts and request identity.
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
