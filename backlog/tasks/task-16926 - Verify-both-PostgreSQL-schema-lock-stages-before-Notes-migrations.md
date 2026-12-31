---
id: TASK-16926
title: Verify both PostgreSQL schema lock stages before Notes migrations
status: Done
labels:
- tests
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three Notes migration tests mistake the predecessor read for the locked version read that drives migration. Make each assertion check the ordering under the advisory lock and keep the row lock mandatory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check that predecessor inspection follows the advisory lock, then require a row lock before the version 58, 59 and 63 steps.
- [x] #2 Preserve policy and timeout ordering checks and confirm incorrect sequences fail.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The original three tests failed with an empty keyword map in place of lock=True. Test-only repair for dev, including the Sync failure in #5884. ADR assessment found no new decision. PostgreSQL behavior and schema are unchanged.
Three original assertions failed because the v99 check inspects the predecessor before taking the version row lock. The new regression test rejects premature inspection, late locking, an unlocked read and a second unlocked read after locking. The live v58 test saw the other tenant’s edge with the setup superuser. It now connects both clients through the repository fixture that verifies the role lacks SUPERUSER and BYPASSRLS. Four focused tests and 11 checks with PostgreSQL passed, including a real lock timeout check and tenant isolation. Ruff passed with no new formatting differences. Bandit reported only test assertions.
ADR required: no — test-only migration lock assertion and RLS fixture repair with no architectural or schema change. Review follow-up: reused pg_restricted_backend directly inside try/finally in test_postgres_notes_link_same_edge_scope_is_tenant_isolated_by_rls (preventing leaked psycopg_pool worker threads during teardown); removed import-time _LIVE_POSTGRES_DSN skipif in favor of @pytest.mark.postgres + @pytest.mark.owner_isolation so the shared fixture controls availability and TLDW_TEST_POSTGRES_REQUIRED=1.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use one migration test helper to check the advisory lock before predecessor inspection and require the final version read before each of the three steps to take the row lock. Retain the branch, timeout, policy and version ordering checks. Exercise the v58 policy with restricted clients so the server enforces row-level security. No production code or user documentation changed.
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
