---
id: TASK-16456
title: 'Fix the eight deferred minors from the chat composer Tools redesign and reconcile
  with #3071'
status: In Progress
labels:
- frontend
- chat
- review
references:
- apps/packages/ui/src/hooks/chat/usePromptPersistence.ts
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #5483 fixes the eight minors deferred by the final review of #5048 (stored prompt hydration, Compare from the picker, chat-level settings leaking to other pages, default instructions saving, Tools row loading/a11y gaps, malformed or briefly unreadable chat records, a real-loader integration test, unrun e2e specs). Dev moved under it: #3071 made /chat ignore the stored system prompt in both directions, which the redesign spec wants (a new chat starts from the default prompt), so the merge takes that and drops the saved-chat-only guard. ADR required: no — keeps the existing per-chat storage and ownership model.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the eight minors has a test that failed before its fix
- [x] #2 Merge with dev keeps #3071's prompt isolation and the branch's retry and record checks, with both sides' tests passing
- [ ] #3 Frontend gates, type check and a live browser check of the final commit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Merged origin/dev (a7ecd7b4345 #3071 and later). usePromptPersistence takes dev's version: /chat ignores the stored prompt for drafts too, as the spec says (a new chat starts from the default prompt); the old 'still restores into a new draft' test is replaced and fails on the pre-merge code. useChatToolState keeps the branch's version (retry, record checks, merge of pending edits), which covers everything dev's copy did. Gates: check-shared-hooks 0 failures; strict tsc 0; strict ratchet 13 new files pass; tsc 69 = dev's 69, identical set; 15 targeted Vitest files 357/357.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
