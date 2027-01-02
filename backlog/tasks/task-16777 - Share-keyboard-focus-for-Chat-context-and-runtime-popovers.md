---
id: TASK-16777
title: Share keyboard focus for Chat context and runtime popovers
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
#3132 N24: reuse the shared nonmodal popover behavior on the side panel so context and runtime controls have consistent keyboard entry and dismissal.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Conversation context has a named dialog and Escape restores the trigger without interfering with a nested assistant picker.
- [x] #2 Runtime keeps first-control keyboard entry and outside clicks no longer steal focus.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Adopt the shared nonmodal dialog hook and preserve first-control entry for Runtime. Reproduced two failures before implementation. vitest run ConversationContextPopover sidepanel-composer-share ControlRow PlaygroundToolsPopover.voice-availability passed 63 tests. Chrome fixture at 375px with stubbed panel children verified entry, Escape and outside-click focus on both popovers. Rechecked full-page Tools with a real nested Select in Chrome. Scoped ESLint and TypeScript passed. Scoped Bandit found no Python lines. No documentation change needed.
Formerly task-16474 on the #3132 branch. Renumbered by TASK-16775 to preserve the unrelated dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Conversation context and Runtime now share dialog names, trigger relationships and keyboard behavior. Escape in a portaled picker leaves the parent open and outside clicks keep focus.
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
