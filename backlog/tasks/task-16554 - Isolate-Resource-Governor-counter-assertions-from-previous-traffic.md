---
id: TASK-16554
title: Isolate Resource Governor counter assertions from previous traffic
status: Done
labels:
- tests
- metrics
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A full 10000-entry history cannot grow even as new records arrive. Exercise the existing governor events in a separate registry, without losing the assertions on unbounded labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The decision, denial and refund counts are asserted even with a full pre-existing registry.
- [x] #2 No per-entity labels are recorded on these counters and previous state is restored.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. No change to the rate or metrics policies under ADR-056. Reproduced on unchanged dev and during #5482 verification. The fixed history size prevented the old relative count assertion from passing.
The original relative check failed on dev with the 10000-entry decision ring full. Ran the new assertions twice with that pre-existing full registry and verified the same registry and contents afterwards. The one-entry environment also passed after setting test capacity for three decisions. All nine Resource Governance metrics tests passed. No change to production or the metric names and labels.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give the governor test its own registry with room for all three decisions. Assert two allows, one denial and one refund, and check every sample for the absence of an entity label. Restore the previous registry and setting on teardown.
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
