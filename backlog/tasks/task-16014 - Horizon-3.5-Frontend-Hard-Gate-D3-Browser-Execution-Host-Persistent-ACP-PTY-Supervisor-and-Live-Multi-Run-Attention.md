---
id: TASK-16014
title: 'Horizon 3.5: Frontend Hard Gate D3 Browser Execution Host, Persistent ACP/PTY
  Supervisor, and Live Multi-Run Attention'
status: Done
labels:
- chat
- webui
- d3
- frontend
- horizon-3
dependencies:
- TASK-16010
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mount persistent BrowserExecutionHost outside route children in _app.tsx and options-app.tsx with SharedWorker/fallback single-generation lease, ACP/PTY WS ownership with last_sequence replay, canonical useACPAgents auth fix, and live multi-run/approval/ask_user attention projection in ChatSidebar.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Detaching /chat never cancels server ACP run or kills PTY; reattach replays missed events by sequence
- [ ] #2 NeedsAttentionSection ranks live multi-run approvals, ask_user, failed, and active runs and routes clicks into /chat
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented D3 BrowserExecutionHostClient (SharedWorker + tab_fallback, compare-and-set generation lease, observer-only detach, sequence replay dedup, persistent PTY scrollback), useAgentWorkbenchStore, BrowserExecutionHost mounted in _app.tsx and options-app.tsx, useACPAgents canonical auth fix, and multi-run/fleet chat-attention routing to /chat?chat=...&session=.... Verified 9/9 new Vitest + 57/57 (490 tests) Sidepanel regression passed.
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
