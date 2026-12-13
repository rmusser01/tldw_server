---
id: TASK-16417
title: Keep legacy chat instructions visible after a failed history read
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repair #5048 so that temporary history read failures do not hide saved instructions. Carry forward the selected-prompt protections in #4821.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed history read must not mask legacy instructions with a permanent override.
- [ ] #2 The Stage 4 instruction and character tests pass after integration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5048 and Docs/Design/plans/2026-12-11-chat-composer-tools-rows-stage-4.md. Existing history ownership and storage semantics apply. No new ADR needed.
Separate ID from the concurrent Stage 3 repair in #4821.
A failed history lookup produced an empty cached override. A separate failed cache write cleared good instructions and disabled subsequent saves. Both reproduced in isolation, then all 11 useChatToolState tests passed. No Python changes for Bandit. Next verify Stage 4 on the repaired #4821 parent.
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
