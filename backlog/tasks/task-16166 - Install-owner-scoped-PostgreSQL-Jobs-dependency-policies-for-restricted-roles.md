---
id: TASK-16166
title: Install owner-scoped PostgreSQL Jobs dependency policies for restricted roles
status: To Do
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
- [ ] #1 A restricted runtime using the standard installer grants can add and read a valid dependency between its same-domain jobs, including after installing the schema twice.
- [ ] #2 Missing owner context, a different owner, and disallowed domains cannot read or mutate the dependency. Preserve existing administrator behavior and existing checks on both endpoints of an edge.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Discovered during TASK-15721 follow-up. Kept separate from the initial queue-wait observation change in #4502. Native control from /private/tmp/tldw-backend-audit-batch.uircKbzq/owner-dependency-rls-control.log. Checked current dev, audit task records and 134 open PRs for an existing fix.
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
