---
id: TASK-15798
title: Resume interrupted Research runs from their last delivered event
status: Done
labels:
- webui
- research
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A network failure after one or more delivered Research events discards the updated cursor. The next stream request can replay already rendered progress or a checkpoint. Follow-up to TASK-15723.205.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After starting at 30 and delivering 31 and 32, a network reset reconnects with 32 in both after_id and Last-Event-ID. Only later events reach the subscriber.
- [x] #2 Unidentified and out-of-order frames cannot move the cursor backwards. Terminal, normal EOF, unsubscribe and recovery retain their established behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduce the partial stream using the existing service, preserve the cursor at subscription scope, and verify real SSE framing, replay, and cancellation. PR #3747 is the only open change to researchRuns.ts. No new ADR is required for this existing cursor contract.
Before the repair the three real-parser controls reproduced both reconnect markers repeating 30 after delivery through 32, a retry after a terminal event, and a live timeout after unsubscribe. The client now advances its cursor after a handler receives an event. Missing or older IDs do not move it backward. The active reader, terminal state and reconnect timer are owned by the subscription. The existing clean EOF reconnect is covered separately. The four focused WebUI suites passed all 49 cases, the Research FastAPI/SQLite endpoint and API suites passed all 21 cases, and scoped TypeScript and ESLint passed. Chromium exercised the shipping SSE service using a real loopback socket. The server broke the connection after the browser received 31 and 32. The retry supplied 32 in the query and header, received only terminal event 33, and reported the single intended network reset. No Python source changed for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Interrupted progress and checkpoint streams resume after their last delivered event. Terminal delivery and leaving the page retire retries.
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
