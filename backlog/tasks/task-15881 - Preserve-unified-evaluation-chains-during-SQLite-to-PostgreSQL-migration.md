---
id: TASK-15881
title: Preserve unified evaluation chains during SQLite to PostgreSQL migration
status: To Do
labels:
- backend-audit
- database
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The evaluations migration CLI on dev 37c94bba52 stops before copying rows. Its generic table sorter treats evaluations_unified.parent_evaluation_id as a dependency cycle. PostgreSQL 18 also lacks 22 of the 36 SQLite unified evaluation columns and three source tables. The existing migration integration test catches every exception and reports a driver skip, including on the live project fixture. This was discovered while verifying the independent G-Eval fixes in PR #3912.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Migrate a current SQLite store with parent and child evaluations into the repository-provisioned PostgreSQL fixture. Preserve the relationship, user data and supported metadata across input order and batch boundaries.
- [ ] #2 Classify every source table and column using the supported SQLite and PostgreSQL schemas. Preserve supported state and diagnose unsupported state before modifying existing target rows. Cover rollback and a repeat invocation.
- [ ] #3 Restrict infrastructure skips to fixture unavailability. A migration regression against an available database must fail the CLI test. Include the current source schema and a populated evaluations_unified row in the integration control.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced independently on pristine dev, PR #3912 and the combined checkout with PostgreSQL 18. The original CLI test reported a skip in all three. In isolated diagnostics, removing only the self-edge exposed a missing webhook_deliveries table. Exercising a populated unified row then reached PostgreSQL undefined-column SQLSTATE 42703. The SQLite chain fixture passes foreign_key_check. PR #3737 changes workflow migration. This follow-up concerns the evaluations path.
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
