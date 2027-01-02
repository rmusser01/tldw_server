---
id: TASK-17882
title: 'Remediate Jobs and Scheduler retroactive review findings (#5015, #5013, #5012,
  #5009, #5008)'
status: Done
labels:
- backend
- jobs
- workflows
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate Important retroactive code review findings across Jobs and Workflows Scheduler: keep dispatch_already_confirmed off SQLite writer lock (#5015), use open_existing_sqlite & avoid PG pool churn/double-init in WorkflowsSchedulerDB.lookup_for_worker (#5012), add restart cooldown on persistent audit sink init failure and preserve idempotent metadata in Jobs/audit_bridge.py (#5013), preserve explicit caller options= in Jobs/pg_util.py negotiate_pg_dsn (#5009), and pass backend='sqlite' in test_jobs_secret_hygiene.py (#5008). ADR required: no (bugfixes and operational hardening inside existing Jobs and Workflows Scheduler modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 dispatch_already_confirmed uses _read_schedules without acquiring the SQLite writer lock
- [x] #2 WorkflowsSchedulerDB.lookup_for_worker does not create empty SQLite dirs/DBs or leak registry entries and avoids PG pool churn or double-init on failure
- [x] #3 Jobs audit_bridge throttles restarts with exponential cooldown on persistent sink init failure and preserves idempotent metadata
- [x] #4 Jobs pg_util.negotiate_pg_dsn never overwrites explicit caller options= on GUC errors and omits passwords from _dsn_signature
- [x] #5 test_jobs_secret_hygiene.py enforces backend='sqlite' and all Jobs/Scheduler tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (3ef3bbbd) fixes: switched _shared_postgres_db_for_worker lookup to workflows_scheduler._INSTANCE with closed-pool guard; guarded _AuditWorker.run() backoff recording on _WORKER_THREAD is self and reset backoff post-join in shutdown_jobs_audit_bridge(); isolated env vars in test_jobs_secret_hygiene.py; added PG shared-pool reuse/closed/mismatch tests and audit backoff recovery + snapshot truncation tests. Re-verified 81/81 tests + ruff diff-ratchet 0 new + guard PASS.
PR #6021 review fixes: inverted WorkflowsSchedulerDB -> workflows_scheduler import via register_shared_postgres_db/unregister_shared_postgres_db (clears layering & db_management_logic_imports ratchets), moved audit_bridge backoff counters into _InitBackoffState dataclass (keeps globals at 2/2) and guarded stale-worker reset with _WORKER_THREAD is self, moved lookup_for_worker unit tests into pytest.mark.unit test_workflows_scheduler_db_worker_lookup.py (clears mock_density), and verified audit_bridge recovery counters before shutdown().
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated Important retroactive code review findings from PRs #5015, #5013, #5012, #5009, and #5008. Converted WorkflowsSchedulerDB.dispatch_already_confirmed to _read_schedules (avoiding SQLite BEGIN IMMEDIATE writer lock); updated WorkflowsSchedulerDB.lookup_for_worker to use open_existing_sqlite on SQLite, reuse the shared scheduler PG pool when matching, and guard getattr(db.backend, '_pool', None) in finally; normalized scheduled_credentials.py run_mode/inputs_json; added bounded exponential restart cooldown on consecutive audit sink init failures and preserved 'idempotent' metadata (plus bounded snapshot strings and sync env capture) in Jobs/audit_bridge.py; prevented Jobs/pg_util.py negotiate_pg_dsn from overwriting explicit caller options= on GUC errors and stripped passwords from _dsn_signature; passed backend='sqlite' in test_jobs_secret_hygiene.py. ADR required: no. Verification: 80/80 targeted Jobs & Workflows Scheduler tests passed, ruff/mypy diff-ratchets 0 new findings, suppression guard PASS, Bandit 0 findings.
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
