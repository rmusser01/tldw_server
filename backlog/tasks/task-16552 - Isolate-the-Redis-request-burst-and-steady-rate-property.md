---
id: TASK-16552
title: Isolate the Redis request burst and steady rate property
status: Done
labels:
- testing
- resource-governance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The stub property can connect to local Redis and switch to the in-memory token bucket. Supply the in-process Redis test client to both governors and retain the burst, retry-after and steady-rate assertions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the six RPM failure at ten seconds and verify every supported gap and rate without a live server.
- [x] #2 Verify in isolation and alongside the governor tests with Redis configured, preserving the production paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This only isolates a test client. ADR-056 governs the unchanged request policy. The existing dev property failed at six RPM after ten seconds both locally and with Redis on a private socket.
Verified 58 tests with a reachable isolated Redis. Retained the six RPM and ten second counterexample explicitly and reran the property. Checked all 260 rate and gap combinations with connection attempts forbidden. Ruff and formatting passed. Bandit reported only test assertions. No production, configuration or documentation changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give the burst and steady governors separate InMemoryAsyncRedis clients so a running Redis service cannot select a different fallback. The property retains its admission and retry-after checks.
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
