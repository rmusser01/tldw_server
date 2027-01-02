---
id: TASK-16484
title: RPG - Replay two-account AI GM session with the default PostgreSQL pool
status: Done
labels:
- rpg
- postgres
- uat
dependencies:
- TASK-16482
references:
- Docs/superpowers/evidence/TASK-16482/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise sustained GM and player traffic, including polling, live AI narration, rapid movement, reconnect, continuation and revocation on a fresh default-size PostgreSQL content pool.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the actual 20-connection default and the two authenticated sessions against live PostgreSQL and a live model.
- [x] #2 Record connection use, request outcomes and persistent state under sustained polling and after the users leave.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify the lifetime rules in Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md. Report Docs/superpowers/evidence/TASK-16482/README.md.
Reconnected to the existing PostgreSQL session after restart. Five bursts of eight simultaneous reads returned 40/40 HTTP 200. The Chrome action and move were 192 ms apart and returned 200 with expected versions 17 and 18. Live local Ollama qwen2.5:0.5b returned a fenced JSON narration. Reconnect verified the narration, one copy of each action, Sable at D2 and no private state. Chrome request timeout changed from 10 s to 90 s only in the disposable profiles following the slow responses tracked in TASK-16486. Server and PostgreSQL settings unchanged.
On PostgreSQL 18.7 at the unmodified pool maximum of 20, both views polled for over 10 minutes together and 263 RPG requests completed. There were 251 successes, 11 expected denials, one deliberate 409 and no 5xx. The peak was 13. At 45.6 seconds after the last request all 13 were available, 11,949 native content returns matched gets and 325/325 maintenance checkouts were returned. Continuation kept sheets and board while omitting private notes, table chat and access grants. Revocation blocked reads, new writes and retries. 275 RPG tests passed. No code in the replay item. Bandit passed for TASK-16485. Browser timeouts and six cache warnings tracked in TASK-16486.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed the same two-account flow against live PostgreSQL and local Ollama with no pool override. The worker released every checkout and every authorization check held. The desktop client wait was increased only in the temporary browser profiles after slow responses.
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
