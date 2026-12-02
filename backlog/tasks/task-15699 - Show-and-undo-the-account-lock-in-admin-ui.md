---
id: TASK-15699
title: Show and undo the account lock in admin-ui
status: To Do
labels:
- authnz
- admin-ui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ServerAdminPage shows Locked and Unlock (TASK-15698); the standalone admin-ui users list and detail pages show nothing about a lock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 admin-ui's users list shows locked accounts
- [ ] #2 admin-ui unlocks an account through POST /api/v1/admin/users/{user_id}/security-unlock with its privileged-action dialog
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
