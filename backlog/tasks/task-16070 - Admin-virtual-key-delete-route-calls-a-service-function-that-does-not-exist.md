---
id: TASK-16070
title: Admin virtual-key delete route calls a service function that does not exist
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682, not reproduced. DELETE /api/v1/admin/users/{user_id}/virtual-keys/{key_id} (endpoints/admin/admin_api_keys.py, admin_delete_virtual_key) calls admin_api_keys_service.revoke_api_key(principal, user_id, key_id, db=db, ...), which the service does not define (it has revoke_user_api_key), so the route answers 500 before any write and the key stays usable. Once repaired it must not hold the request transaction while the key manager writes through its own pool connection (TASK-15682).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test shows the route's answer and that the key still works afterwards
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
