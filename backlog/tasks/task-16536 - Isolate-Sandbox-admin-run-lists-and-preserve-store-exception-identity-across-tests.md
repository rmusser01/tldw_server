---
id: TASK-16536
title: Isolate Sandbox admin run lists and preserve store exception identity across
  tests
status: Done
labels:
- testing
- sandbox
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The cluster mode tests reload the store module and leave the orchestrator catching an obsolete exception type. Admin list tests seed the same default service across cases. Reproduce both order dependencies and keep request assertions intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cluster settings tests followed by a mismatched idempotency retry still return 409 with the prior ID.
- [x] #2 Admin owner, phase and pagination totals use a fresh service in each test, including reversed seed order.
- [x] #3 Run the full Sandbox suite and isolated PostgreSQL coverage. Record any environment exclusions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only follow-up to #5397. Reproduced the stale exception and pagination count on untouched dev d7b1ea7de44. Plan: replace reload with the supported cache reset, isolate admin service and verify both orders then the full suite. No ADR needed. ADR-010 runtime ownership is unchanged.
On dev, running test_store_env_overrides_stale_settings_attrs before test_idempotency_conflict_on_mismatch leaked the store exception instead of HTTP 409. Running the owner and phase filter before the pagination case produced 4 matches instead of 2. Sandbox conftest already clears the configured store cache before every case. The router keeps a separate service reference across cases.
The two failing orders passed in both directions (4 tests each), plus four isolated PostgreSQL tests. Two cold starts reached the WS startup timeout. Running the full suite in file order with lightweight startup passed 1124 and skipped 24, with a Lima log-count failure and an audit lock bound to a different event loop at cluster fixture setup. Rechecked with CI process boundaries and unchanged assertions and timeouts. All 26 Lima tests, 22 cluster, readiness and idempotency tests (3 intentional skips), and 81 admin and artifact tests passed, including both prior failures. Ruff, scoped mypy ratchet and shard coverage passed. Bandit reported test assertions only. No production or public API change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep store exception identities stable across configuration tests and give admin pagination its own service so unrelated runs cannot affect totals.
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
