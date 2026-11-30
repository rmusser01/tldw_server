---
id: TASK-15880
title: Serialize PostgreSQL Jobs schema initialization during concurrent worker startup
status: In Progress
labels:
- backend-audit
- jobs
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several workers starting together can deadlock while opening a Jobs database using the normal schema-initialization path. On a pre-provisioned PostgreSQL 18 database, one of four concurrent JobManager constructors succeeded and three raised SQLSTATE 40P01 before processing any jobs. This was observed independently of claim quotas while investigating TASK-15721.1291.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Independent workers starting together through the default Jobs manager initialization complete on a freshly provisioned and on an existing PostgreSQL Jobs database without a schema deadlock.
- [ ] #2 A failed initialization leaves a subsequent worker able to initialize successfully. Already-provisioned deployments that disable application-managed schema initialization retain that behavior.
- [ ] #3 A deterministic native PostgreSQL regression exercises normal manager startup and confirms that the resulting schema supports enqueue and claim.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev f089b7c072 with the repository's isolated PostgreSQL fixture, the ordinary JobManager constructor and schema initialization enabled. One manager first provisioned the schema, then four workers started together. Three received psycopg DeadlockDetected (40P01). Relevant entry points are tldw_Server_API/app/core/Jobs/manager.py and pg_migrations.py. PR #3874 addresses the independent lease quota issue. This record tracks startup only.

Started on `codex/jobs-concurrent-schema-startup-15880` from dev at `8c0c7b72a4`. Serialize schema initialization over the full PostgreSQL Jobs bootstrap for workers using ordinary manager construction. Exercise fresh and existing databases, retry, pre-provisioned deployments, and enqueue/claim after concurrent startup.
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
