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
- [x] #1 Independent workers starting together through the default Jobs manager initialization complete on a freshly provisioned and on an existing PostgreSQL Jobs database without a schema deadlock.
- [x] #2 A failed initialization leaves a subsequent worker able to initialize successfully. Already-provisioned deployments that disable application-managed schema initialization retain that behavior.
- [x] #3 A deterministic native PostgreSQL regression exercises normal manager startup and confirms that the resulting schema supports enqueue and claim.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev f089b7c072 with the repository's isolated PostgreSQL fixture, the ordinary JobManager constructor and schema initialization enabled. One manager first provisioned the schema, then four workers started together. Three received psycopg DeadlockDetected (40P01). Relevant entry points are tldw_Server_API/app/core/Jobs/manager.py and pg_migrations.py. PR #3874 addresses the independent lease quota issue. This record tracks startup only.

Started on `codex/jobs-concurrent-schema-startup-15880` from dev at `8c0c7b72a4`. Serialize schema initialization over the full PostgreSQL Jobs bootstrap for workers using ordinary manager construction. Exercise fresh and existing databases, retry, pre-provisioned deployments, and enqueue/claim after concurrent startup.
Published https://github.com/rmusser01/tldw_server/pull/3878 against dev, implementation d36782a48d71c65b38ea95e9e2b4b7158d0405f1. On the repository’s isolated PostgreSQL 18 fixture, pristine dev failed four of five new startup controls: independent fresh-schema workers collided in the catalog, existing-schema workers deadlocked (40P01), direct helpers ran during concurrent-index installation, and a competing installer ignored the new lock. All five pass on the branch. The four-process tests use one direct installer and three independent JobManager instances on an already-created empty database or an existing Jobs schema, then exercise enqueue/claim. The remaining cases cover a native migration error and same-database retry, a contended initializer timeout, external-schema operation and three standalone helpers. The original four-JobManager reproduction independently returned four successes. The broader Jobs migrations, RLS, archive, manager, resource and claim suites passed 481 tests with two existing SQLite crypto probes skipped. Both opt-in native outbox HTTP/SSE checks passed. Documentation refresh/ID checks passed 45 and the canonical tracker/ID gate passed 15. Ten Python files compiled, Ruff returned zero findings, and production Bandit matched dev (one existing B608). The Jobs guides document bounded advisory-lock waits, session affinity, and JOBS_PG_SKIP_SCHEMA_INIT. ADR assessment: no new decision is required. The fix preserves the existing Jobs schema, manager/API and external-provisioning contracts, and reuses snapshot-free session advisory locks already used by Jobs. Cluster/database creation was outside the native verification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Serialized normal PostgreSQL Jobs startup and standalone schema helpers across every schema phase on one owning session, including transactional migrations, concurrent indexes and optional RLS setup. Waiting workers use bounded snapshot-free polls. Four independent processes succeeded on fresh and existing Jobs schemas, genuine failure and lock contention were retryable, and externally provisioned workers could enqueue and claim under contention. Published and verified in https://github.com/rmusser01/tldw_server/pull/3878.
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
