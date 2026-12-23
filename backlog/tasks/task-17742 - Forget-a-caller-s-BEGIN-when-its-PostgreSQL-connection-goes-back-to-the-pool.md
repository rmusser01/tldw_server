---
id: TASK-17742
title: Forget a caller's BEGIN when its PostgreSQL connection goes back to the pool
status: To Do
labels:
- database
dependencies:
- TASK-17739
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of TASK-17739. PostgreSQLBackend._begun remembers the connections on which a caller sent BEGIN, and only disconnect() and the next statement clear it. A connection that goes back to the pool keeps its mark, and a new connection can get the same id(). No route is known where this matters, because the next checkout runs a statement first. If one appears, a write after a plain read would be lost again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A connection that is returned to the pool or discarded no longer counts as begun by a caller.
- [ ] #2 A test returns a connection after BEGIN, borrows it again, reads with the driver's own cursor and then saves a write through savepoint_transaction().
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
