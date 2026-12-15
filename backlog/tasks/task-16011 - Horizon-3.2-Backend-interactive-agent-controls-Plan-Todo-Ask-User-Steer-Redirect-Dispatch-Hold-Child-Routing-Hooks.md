---
id: TASK-16011
title: 'Horizon 3.2: Backend interactive agent controls (Plan/Todo, Ask-User, Steer/Redirect,
  Dispatch Hold, Child Routing, Hooks)'
status: Done
labels:
- chat
- acp
- backend
- horizon-3
dependencies:
- TASK-16010
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement backend interactive ACP controls A05-A06, A09-A11, A15-A16, B01-B03 agent-child routing delta, and D01 cache/child usage attribution with REST and WS parity.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Typed plan_update distinct from model thinking
- [x] #2 Structured ask_user card with expiry, cancel, attempt fencing, zero silent preselection
- [x] #3 Explicit steer, redirect, dispatch_hold, agent-created child route resolution, and SSRF-checked hooks pass pytest
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented H3.2 interactive_controls.py and REST/WS ACP controls: typed plan_update distinct from thinking, structured ask_user with zero silent preselection & attempt fencing, safe-boundary steer, interrupting redirect, emergency dispatch_hold (409 dispatch_held), 09-23 pre-creation agent child route resolution, cache/child usage with unknown cost = None, and bounded pre/post-tool hooks + ADR-026 SSRF-guarded webhooks. Verified 7/7 pytest and 0 Bandit issues.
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
