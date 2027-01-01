---
id: TASK-16070
title: Admin virtual-key delete route calls a service function that does not exist
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682, not reproduced. DELETE /api/v1/admin/users/{user_id}/virtual-keys/{key_id} (endpoints/admin/admin_api_keys.py, admin_delete_virtual_key) calls admin_api_keys_service.revoke_api_key(principal, user_id, key_id, db=db, ...), which the service does not define (it has revoke_user_api_key), so the route answers 500 before any write and the key stays usable. Once repaired it must not hold the request transaction while the key manager writes through its own pool connection (TASK-15682).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test shows `DELETE /api/v1/admin/users/{user_id}/virtual-keys/{key_id}` answers 200, the key is revoked, `validate_api_key` no longer accepts it, a second DELETE answers 404, and the route holds no request transaction.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The route called revoke_api_key, which the service does not define; it now calls revoke_user_api_key and takes no request transaction. Commit fd4aec207a. Tests: AuthNZ_SQLite/test_admin_key_rotation_handoff.py::test_virtual_key_delete_revokes_the_key_of_the_named_user_only (200, key revoked, validate_api_key refuses it, second DELETE 404, no request transaction) and the extended PostgreSQL AuthNZ_Postgres/test_admin_endpoints_pg.py. DoD #4: ruff S rules; Bandit not installed locally.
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
