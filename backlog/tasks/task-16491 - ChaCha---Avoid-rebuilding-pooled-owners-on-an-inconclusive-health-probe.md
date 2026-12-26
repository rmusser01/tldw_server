---
id: TASK-16491
title: ChaCha - Avoid rebuilding pooled owners on an inconclusive health probe
status: Done
labels:
- performance
- chacha
- postgresql
references:
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16486 a one-second probe deadline led to a 13.032-second owner acquisition during a 19.975-second event write with a loaded host. Distinguish a slow pooled probe from a reported failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A slow PostgreSQL health probe does not trigger an owner rebuild or a false freshness stamp. Keep actual probe failures actionable.
- [x] #2 Prove behavior under concurrent access and retain SQLite and PostgreSQL checkout ownership tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. Preserve ADR-020 and ADR-080. No new storage or ownership contract. See TASK-16486.
99 cache, HTTP lifecycle, SQLite and PostgreSQL health tests passed, plus the focused cancellation regression. In the live check the read returned 200 in 1.096 s while the independent probe succeeded after 2.512 s. All 11 probes succeeded without eviction. Ruff and Bandit clean on this scope. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share independent PostgreSQL probes, retain the one-second caller wait, and apply only the real outcome to the checked instance. Failed checks still evict.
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
