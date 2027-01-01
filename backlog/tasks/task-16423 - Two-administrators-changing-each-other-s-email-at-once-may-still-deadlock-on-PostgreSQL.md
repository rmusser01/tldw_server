---
id: TASK-16423
title: Two administrators changing each other's email at once may still deadlock on
  PostgreSQL
status: To Do
labels:
- authnz
- admin
- postgres
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the pre-push review of PR A (TASK-16076). TASK-16076 made the target-row locks take FOR NO KEY UPDATE, which does not conflict with the key-share lock that an acting administrator's foreign-key reference holds on their own users row (ADR 104: only the mailed step-up token form inserts such a reference). On PostgreSQL an UPDATE that changes a column with a unique index usable by a foreign key takes FOR UPDATE instead, and users.email is VARCHAR(255) UNIQUE (DB_Management/Users_DB.py:232). So in update_user (admin_users_service.py, the email = $N write) two administrators who each change the other's email at the same moment, both with the mailed step-up token, can still deadlock: each UPDATE waits for the other's key-share lock. Not reproduced; inferred from the schema and PostgreSQL's row-lock rules. The CHANGELOG and ADR 104 claim the fix only for role, password reset, MFA requirement and deactivation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A PostgreSQL test in the style of test_admins_acting_on_each_other_at_once_both_succeed_pg shows whether two mailed-token email changes of each other deadlock; if they do, they no longer do (or ADR 104's Known limits records why not).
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
