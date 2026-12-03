---
id: TASK-15699
title: Show and undo the account lock in admin-ui
status: To Do
labels:
- authnz
- admin-ui
priority: high
updated_date: 2026-12-03 04:20
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ServerAdminPage shows Locked and Unlock (TASK-15698); the standalone admin-ui users list and detail pages show nothing about a lock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 admin-ui's users list shows locked accounts
- [ ] #2 admin-ui unlocks an account through POST /api/v1/admin/users/{user_id}/security-unlock with its privileged-action dialog
- [ ] #3 A fixture-provided security_locked_at is visibly represented in list and detail, including when is_active is true.
- [ ] #4 Use the documented privileged confirmation to unlock a disposable account, then reload to observe the state; no mutation on cancel/denied confirmation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Standalone admin audit TASK-15942, origin/dev bed3886c14f123f6ce5b30ef760b64337e71225e.

Rechecked existing TASK-15699: the standalone /users and /users/[id] profile/security card and client still lack a lock indicator and unlock action. The current FastAPI models already include security_locked_at, and the scoped administrative unlock endpoint accepts SecurityUnlockRequest. Add this evidence to the existing open record; the end-user Server Admin work completed under TASK-15698.

admin-ui/app/users/page.tsx:1562–1675; admin-ui/app/users/[id]/components/UserProfileCard.tsx:89–150; admin-ui/app/users/[id]/components/UserSecurityCard.tsx:73–113; admin-ui/app/users/[id]/hooks/use-user-security.ts; admin-ui/lib/api-client.ts:649–736; tldw_Server_API/app/api/v1/schemas/admin_schemas.py:101,190,213; tldw_Server_API/app/api/v1/endpoints/admin/admin_user.py:478–487. Scope-eligible admin JWT or authorized single-user; distinguish suspension from account activation.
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
