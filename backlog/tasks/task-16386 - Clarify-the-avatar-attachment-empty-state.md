---
id: TASK-16386
title: Clarify the avatar attachment empty state
status: Done
labels:
- frontend
- chat
- copy
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4219
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the #3132 glossary to the avatar setup message shown when the conversation picker has no chats.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The empty state tells users to start a chat and return to attach their avatar.
- [x] #2 The message explains that a workspace attachment is available before the first chat.
- [x] #3 The component fallback and English locale messages agree.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This updates one message within the existing avatar attachment flow. Plan: test the empty dialog state, update its fallback and locale text, and verify the avatar attachment tests.
Verification: 109 focused avatar, side-panel and glossary tests passed. The two English locale files match. Scoped ESLint produced no new findings and shared UI typecheck matches the 12 existing dev diagnostics. Bandit found no Python in the touched scope.
Rebased #4219 onto fefbdfe348. Renumbered from TASK-16009 because dev uses that ID for another task. New ID TASK-16386. Reviewed the pre-chat workspace attachment instructions and locale consistency. 18 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The avatar attachment empty state tells users to start a chat and explains how to choose Workspace before a chat exists.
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
