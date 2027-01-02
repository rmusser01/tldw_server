---
id: TASK-16878
title: Support keyboard cancellation and focus recovery when renaming a Chat header
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The editable workspace title commits on blur but provides no keyboard exit without saving. Give the title button an action description and use the glossary term chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Escape discards edits without a rename and Enter commits once. Restore focus to the title after keyboard completion and respect IME composition.
- [x] #2 Tab keeps its destination and the existing blur commit. Verify in Chrome and test the parent state.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the current header and title owner lifecycle under ADR-151. Four red tests before the change. bunx vitest run --maxWorkers=2 ChatHeader Header.character-mode Header.share-links useActiveChatTitle NotesSaveStatus useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 130 tests in 9 files. Playwright Chrome with a controlled ChatHeader and real Ant input at 320/375/768/1024/1920 verified Escape discard, Enter and Tab commit counts, IME guard, return focus and overflow. Browser fixture used seeded state without a live server. Shared hooks, scoped and strict TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rename chat now lets keyboard users discard edits and recover focus on the title. Tab still saves and advances focus.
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
