---
id: TASK-16493
title: ChaCha - Investigate cold PostgreSQL owner initialization exceeding 30 seconds
  during RPG startup
status: To Do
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
- [ ] #1 Measure cold and warm owner opens and identify avoidable work or contention in schema setup.
- [ ] #2 Verify the normal initialization budget and simultaneous owner access under load with default pool limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The second GM campaign read succeeded in 3.475 seconds once startup work progressed. The first failure preceded inference. The content pool had spare capacity. Related to TASK-16492, independent of TASK-16494.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
