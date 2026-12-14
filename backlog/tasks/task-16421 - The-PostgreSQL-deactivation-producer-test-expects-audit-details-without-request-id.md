---
id: TASK-16421
title: The PostgreSQL deactivation producer test expects audit details without request_id
status: To Do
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
- [ ] #1 The test expects request_id in the deactivation audit details and passes on PostgreSQL.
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
