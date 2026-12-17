---
id: TASK-16482
title: RPG - Investigate PostgreSQL content pool timeouts during sustained two-user
  polling
status: Done
labels:
- rpg
- postgres
- bug
dependencies:
- TASK-16527
references:
- Docs/superpowers/evidence/TASK-16482/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the local PostgreSQL 18.7 playthrough, repeated RPG and shared view polling eventually returned 500 responses. ChaCha health probes evicted cached owners. Collections also logged PoolTimeout. At the time of inspection the 20 content connections showed idle COMMIT and no database lock wait. Establish which operation holds each checkout and distinguish contention from leaks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce a prolonged two-account run with the default pool and measure checkout and return counts for shared, GM and other active requests.
- [x] #2 Verify steady-state polling and recovery with bounded checkout usage, no spurious 500 responses and continued membership checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up from TASK-16481. See Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md. ADR required: no for investigation. Consult Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md before any ownership change. The live test used a temporary restart with a larger content pool for diagnosis. Root cause unconfirmed.
Trace native content-pool checkouts and returns on the default configuration. Use ADR-080 and the existing PostgreSQL fixture for a regression. Verify the cause and the fix with the same workload.
At 249.8 s all 20 slots were held by Notes graph maintenance on 11 executor threads. Two waiters, then four native pool errors before shutdown. GM 510/510 and shared 228/228 returns at exhaustion. Repair tracked as TASK-16485. Default-pool verification in TASK-16484. ADR-080 governs each background pass.
The same two accounts on the patched server completed 263 RPG requests with zero 5xx responses. After disconnect, all 13 opened connections were available. Native content gets and returns matched at 11,949 each, with 325/325 maintenance returns and no pool errors. TASK-16484 records persistence and access coverage. Ruff and Bandit passed on the repair. TASK-16486 tracks separate client delays.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All 20 default pool slots were retained by Notes graph maintenance on 11 long-lived executor threads. TASK-16485 bounds ownership to each pass. The default limit of 20 is unchanged and revocation still blocks reads, writes and old receipts.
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
