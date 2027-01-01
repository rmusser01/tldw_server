---
id: TASK-16421
title: The PostgreSQL deactivation producer test expects audit details without request_id
status: Done
labels:
- admin
- webhooks
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
tldw_Server_API/tests/Admin_Webhooks/test_user_producers_postgres.py::test_postgres_deactivation_captures_user_and_delivery_atomically fails on dev at :319: the deactivation audit row's details carry {'request_id': 'postgres-delete-request'} besides actor_id, target_user_id and reason. dev 88af76b8a2 (TASK-16073.29) added request_id to the deactivation audit details in admin_users_service.py without updating this test. The deactivation itself succeeds (is_active false, event and delivery rows written). The test needs the PostgreSQL fixture, so dev PR CI (static only, ADR-106) does not run it. Found while running the PostgreSQL neighbours of TASK-16076; still failing at origin/dev 97a7593376.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test expects request_id in the deactivation audit details and passes on PostgreSQL.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PostgreSQL 16.16 using the repository fixture and a disposable database. python -m pytest -q tldw_Server_API/tests/Admin_Webhooks/test_user_producers_postgres.py reproduced 1 failure and 1 pass at 22dfbd96c3. The strict details comparison lacked request_id. After the change, 2 passed with 0 skipped. Ruff check and format, git diff --check and Bandit baseline passed (19 existing low, zero new). ADR required: no. Exercises existing contracts without changing architecture or CI policy (ADR-106).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added the request ID expected by the deactivation producer test. The same assertion still checks the entire audit details mapping. No production code changed.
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
