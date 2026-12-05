---
id: TASK-16010
title: 'Horizon 3.1: Hard Gate D5 4-layer non-blocking ACP transport, durable attempts,
  cancel fencing, and Event Bus'
status: Done
labels:
- chat
- acp
- d5
- go
- backend
- horizon-3
dependencies:
- TASK-16009
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete D5 4-layer ACP transport repair across Go tldw-agent (bounded worker dispatch, markClosed, timeouts, cancelable WaitForExit, generation cancel fence), Python ACPStreamClient/ACPStdioClient non-blocking request dispatch, FastAPI WS observer-detach + 0-observer permission parking + SessionEventBus live publish + unified REST/WS admission/409 prompt_busy + REST approval + PermissionDecisionService exact-input grants, verified by real Go-binary wire gate and go test -race.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 go test -race ./... passes in tools/tldw-agent
- [x] #2 Real Go-binary 4-layer D5 wire test passes (A permission wait while B completes, WS disconnect preserves run, session/cancel settles A without affecting B, late approval rejected, REST/WS admission unified)
- [x] #3 SessionEventBus publishes live ACP notifications for reconnect replay and multiplex
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed D5 4-layer non-blocking ACP transport across Go (bounded worker dispatch, ErrOverloaded -32001, markClosed on error, timeouts, cancelable WaitForExitContext, attempt/generation cancel fence), Python ACPStreamClient/ACPStdioClient non-blocking request dispatch, ACP_Sessions_DB v17 durable attempts/decisions, observer-detach WS, 0-WS permission parking, SessionEventBus live publishing, unified REST/WS admission (409 prompt_busy), and REST exact-input/tier decision + revocation endpoints. Verified with go test -race ./..., real Go-binary 4-layer gate, and 0 Bandit issues.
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
