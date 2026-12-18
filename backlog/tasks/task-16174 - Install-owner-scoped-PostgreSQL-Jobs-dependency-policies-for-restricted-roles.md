---
id: TASK-16174
title: Install owner-scoped PostgreSQL Jobs dependency policies for restricted roles
status: In Progress
labels:
- backend-audit
- jobs-and-storage
- postgres
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While verifying TASK-15721.1290/.1293 on dev bb6ffbec431b, normal same-owner dependency creation failed in two independent native PostgreSQL databases. The role created by the Jobs installer could create and read its parent and child jobs. Adding their dependency failed because the role lacks INSERT on job_dependencies. A control granting INSERT still failed under forced row-level security. The catalog had no policies for this table. Its two policy templates in Jobs/pg_migrations.py reference names outside the installer's scope, and the resulting KeyError is swallowed. Restore the supported same-owner operation and preserve owner/domain isolation for reads and writes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A restricted runtime using the standard installer grants can add and read a valid dependency between its same-domain jobs, including after installing the schema twice.
- [x] #2 Missing owner context, a different owner, and disallowed domains cannot read or mutate the dependency. Preserve existing administrator behavior and existing checks on both endpoints of an edge.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Discovered during TASK-15721 follow-up. Kept separate from the initial queue-wait observation change in #4502. Native control from /private/tmp/tldw-backend-audit-batch.uircKbzq/owner-dependency-rls-control.log. Checked current dev, audit task records and 134 open PRs for an existing fix.
Fix the installer grants and add the parent-job scope predicates for the dependent and prerequisite. Verify the normal installer-created PostgreSQL runtime on fresh and repeated setup, valid same-owner operations and tenant/domain boundaries.
Plan: reproduce public add_job_dependency using the installer-created non-bypassing role on fresh and repeated setup. Install the narrow INSERT grant and atomic dependency policies, reconcile authorized child-side reads with the retained terminal prerequisite snapshot after pruning, then verify scoped Jobs admission, isolation and administrator behavior on PostgreSQL plus neighboring SQLite and PostgreSQL regressions. ADR required: no. This restores the existing Jobs edge owner/domain contract and transaction context without changing queue ownership (Docs/ADR/003-jobs-vs-scheduler-default.md) or introducing new durable authority.
Confirmed the original failures on pg_catalog and the public JobManager.add_job_dependency path. A restricted role could create and read both queued Jobs, but the default role lacked INSERT and even a fixture role with table INSERT had no usable dependency policies. All three initial permanent tests failed before the fix. The dependency policy pair now uses the canonical owner/domain predicates for its child. Mutation also requires the live prerequisite to share its owner and domain. The retained child-owned edge continues to block or cancel work when pruning has removed a terminal prerequisite. The grants and ENABLE/FORCE and policy replacement commit together; an interrupted policy installation leaves previous policy object IDs and grants intact. A separate red control reproduced the partial-grant condition before that transaction fix. The Jobs guide and published copy describe dependency scope. No new ADR or schema version is needed.
Final verification at bb6ffbec431b with this patch: 262 tests passed on each of Python 3.12 and 3.14, with zero skips, failures, or errors. The matrix exercised native PostgreSQL dependency policies and ordinary workflow roles, SQLite/PostgreSQL graph acquisition and pruning, Jobs migrations and scope propagation. Four native tests cover the production-installer role, repeat installation, guarded admissions, failed-parent pruning, and rollback after interrupted policy creation. Differential Ruff and Bandit on the two Python files produced zero new diagnostics. git diff --check and the Jobs guide/published-copy comparison passed.
All 262 selected cases passed on each of Python 3.12 and 3.14, with no skips, including four native installer-role controls. Touched-file differential Ruff and Bandit, canonical task validation and synchronized guides passed.
Published the verified follow-up against dev. https://github.com/rmusser01/tldw_server/pull/4504 remains In Progress pending merge.
Renumbered the Jobs dependency policy record from TASK-16166 to TASK-16174 to resolve the collision with the older SQLite migration record in PR #4481. Confirmed the new ID was unallocated on dev and across all 7,176 changed paths in 148 open PRs, including paginated file lists. Implementation and verification remain in PR #4504.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A Jobs role with matching owner and domain can add and read its dependencies on PostgreSQL. The installer atomically installs the policies, enables and forces row-level security, and grants only INSERT on the edge table. Writes require two same-owner, same-domain Jobs, while the child keeps its prerequisite snapshot after normal pruning.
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
