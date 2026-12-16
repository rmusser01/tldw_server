---
id: TASK-16493
title: ChaCha - Investigate cold PostgreSQL owner initialization exceeding 30 seconds
  during RPG startup
status: Done
labels:
- postgres
- performance
- rpg
references:
- Docs/superpowers/evidence/TASK-16492/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16492 saw a first authenticated campaigns read return 503 at 30.484 seconds under heavy host contention during a cold WebUI build. The runtime traceback sampled postgres_schema._sync_postgres_sequences inside _initialize_schema_postgres. The pool had spare capacity. Distinguish initial schema work from the slow cached health probe already covered by TASK-16491.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Measure cold and warm owner opens and identify avoidable work or contention in schema setup.
- [x] #2 Verify the normal initialization budget and simultaneous owner access under load with default pool limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The second GM campaign read succeeded in 3.475 seconds once startup work progressed. The first failure preceded inference. The content pool had spare capacity. Related to TASK-16492, independent of TASK-16494.
Measure sequence repair across the full migration chain and concurrent owner access against PostgreSQL. See Docs/superpowers/evidence/TASK-16495/README.md. ADR assessment: implementation optimization under existing storage rules, no new ADR.
Concurrent restricted PostgreSQL 18.7 fixture reproduced the lock deadline at 30.05 s, prior to gameplay. The legacy version scripts repeated the full inventory of sequence lock, MAX and rollback operations and search DDL. On empty installations only, keep four serial maintenance boundaries (v4, v52, v67, final), install the trigger at v5 and reconcile once. Batch fixed migration and policy SQL within each version. Existing or unversioned populated serial inventories keep the original repair path. Two concurrent opens took 14.33/14.30 s cold and 1.53/1.58 s warm with four scans cold and none warm. Ruff clean. Bandit only reported pytest assertion statements. Expanded PostgreSQL tests running. Default pool validation to follow in TASK-16495.
The shared sync_log from Media is handled by v4 and is not a marker for a prior ChaCha installation. The regression reproduced the 30s timeout in that configuration. All 12 restricted cold-start and sequence ownership cases passed after the fix, including simultaneous Media-first and empty starts (worst 26.99 s). The default 20-slot live content pool installed in 20.961 s with four passes. Initial concurrent campaign reads finished in 6.91 and 7.03 s, then 1.34 s warm, with no additional scans. Older tests tracked in TASK-16496 and TASK-16498. Startup targeting tracked in TASK-16497. Ruff and Bandit have no new findings. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Coalesced cold serial repair and batched installation SQL, preserving legacy upgrades and warm checks. Both restricted owners opened within the existing budget.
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
