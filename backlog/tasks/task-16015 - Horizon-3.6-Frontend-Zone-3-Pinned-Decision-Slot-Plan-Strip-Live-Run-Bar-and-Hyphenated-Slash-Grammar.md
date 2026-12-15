---
id: TASK-16015
title: 'Horizon 3.6: Frontend Zone 3 Pinned Decision Slot, Plan Strip, Live Run Bar,
  and Hyphenated Slash Grammar'
status: Done
labels:
- chat
- webui
- frontend
- horizon-3
dependencies:
- TASK-16014
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Build calm-by-default Zone 3 agent controls above /chat composer: Scoped Approval, Ask-User, and Foreground Lesson Review cards, collapsible Plan/Todo strip, Live Run Bar (Steer/Redirect/Queue/Stop/Hold with D6 context-epoch adoption), and hyphenated Console slash commands.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Zero agent DOM renders when unbound/idle
- [ ] #2 Scoped approvals, Ask-User, Lesson Review, Plan strip, Live Run Bar, and hyphenated slash commands pass Vitest and token guard
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Zone 3 AgentPlanStrip, AgentPinnedDecisionSlot (Scoped Approval, un-preselected Ask-User, foreground Lesson review), AgentLiveRunBar (Steer/Redirect/Queue/Stop/Hold + D6 context-epoch banner), AgentZone3Dock mounted calmly in PlaygroundForm.tsx, PlaygroundSendControl active-run split actions, and hyphenated Console slash commands with C03 two-Enter unknown command guard. Verified 9/9 Vitest (including semantic token guard) and 0 ESLint errors.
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
