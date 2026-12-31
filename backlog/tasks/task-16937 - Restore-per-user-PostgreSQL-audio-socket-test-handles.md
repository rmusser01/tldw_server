---
id: TASK-16937
title: Restore per-user PostgreSQL audio socket test handles
status: Done
labels:
- audio
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The nine-session test authenticates three users but now binds every database handle to user 1. Restore the original per-user fixture so persistence and cross-owner checks run against the correct handles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fixture matches 9eb59acfce7 with no production or assertion changes.
- [x] #2 All nine sessions persist and reject cross-owner writes, and every checkout is returned.
- [x] #3 Verify independently on dev and in the #5419 integration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new decision is required. ADR-011 governs Audio API identity. Restore only the PostgreSQL test fixture. Reproduced six persistence warnings on dev and #5419.
Restored the fixture from 9eb59acfce7 without changing any assertion. The full file is byte-identical. All 88 WebSocket and PostgreSQL tests passed on dev, including nine concurrent sessions, owner rejection and final checkout counts. All 223 tests passed with the separate #5419 resolution. The shard, suppression, task-ID, static and Bandit checks found no new issues. No public API or documentation changes. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Each authenticated user now gets the matching database handle in the PostgreSQL audio socket test. The fixture exercises the existing ownership and connection checks without changing production code.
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
