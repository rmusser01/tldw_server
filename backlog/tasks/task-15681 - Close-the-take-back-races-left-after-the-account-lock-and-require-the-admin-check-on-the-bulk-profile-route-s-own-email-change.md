---
id: TASK-15681
title: Close the take-back races left after the account lock, and require the admin
  check on the bulk profile route's own-email change
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15679
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Left open by the account-lock backend (TASK-15679) after its whole-branch review; each is listed as a known limit in ADR 104. (1) Sign-in rehash: endpoints/auth.py rehashes an out-of-date password hash after a successful sign-in with an unconditional UPDATE (services/auth_service.py update_user_password_hash). If a take-back voids the password between the verify and the rehash, the rehash puts the intruder's password back. One request wide, once per account. (2) A password sign-in that verified just before a take-back can create its session just after the take-back's last sweep. (3) POST /api/v1/admin/users/profile/bulk lets an administrator change their own email without the password or the admin step-up: services/admin_profiles_service.py bulk_update_user_profiles calls update_service.apply_updates directly and never reaches command_service._own_email_change_refusal. On dev since the email-change hardening PR; the owner's rule is that an admin changing their own email passes the step-up check. (4) Two behaviours of the fix wave have no test that fails without them. Land before the account-lock WebUI (PR 3b).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The sign-in rehash writes only when the stored hash is still the one the sign-in verified; a test voids the password between verify and rehash and the void survives
- [x] #2 A password sign-in that verified before a take-back cannot leave a working session after it, proven by a test that orders the two
- [x] #3 An administrator changing their own email through POST /admin/users/profile/bulk is refused without the password or the admin step-up, as on PUT /admin/users/{id}, proven by a test
- [x] #4 A test fails if reset-password stops revoking sessions inside the request on PostgreSQL
- [x] #5 A PostgreSQL test fails if change-password, reset-password or the self-service email change reads the credential before the lock guard
- [x] #6 ADR 104 known limits are updated to match
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
AC1: the sign-in rehash is a compare-and-set on the hash the sign-in verified (test_sign_in_rehash_keeps_a_password_a_take_back_voided, test_sign_in_rehash_writes_while_the_hash_is_unchanged, both backends). AC2: the capped session insert reads the lock columns in its transaction and refuses a sign-in whose account read is older than the unlock; password, MFA and SSO pass the second they read the account (test_password_sign_in_that_read_the_account_before_a_take_back_gets_no_session, test_password_sign_in_whose_account_read_was_followed_by_a_take_back_gets_no_session, the two federation callback tests, test_capped_insert_refuses_a_sign_in_that_read_the_account_while_the_take_backs_lock_crossed_a_second). To make that hold, an unlock's credentials_valid_after became the second after the unlock itself, so every unlock waits up to one second and a sign-in to that account in that second is refused once. AC3: built as the owner decided on 2026-11-27 (always skip): apply_updates refuses the caller's own identity.email unless the caller states the own-email check ran, and the bulk route never does (test_admin_changing_their_own_email_in_bulk_is_skipped; other users' addresses still apply). AC4: test_reset_password_revokes_inside_the_request_so_a_failed_revoke_rolls_it_back_pg. AC5: test_identity_write_reads_the_credential_only_after_the_lock_guard_pg (three routes); both were run against the code with the ordering broken and failed. AC6: ADR 104 Known limits rewritten. Left open, all on TASK-15685: a token without a session row minted after an unlock by a request that began before the lock; the SSO callback writing its link after a take-back swept the links; the review minors of the final fix round. Local runs on the final tree (macOS, SQLite and a local PostgreSQL container, one pytest process at a time; CI on a dev pull request runs static checks only, ADR-106): the 16 changed test files in one process 456 passed; tests/AuthNZ_SQLite 719 passed; the PostgreSQL set (account lock, runtime schema, session cap, sessions repo, test_auth_*, forgot-password flow, tests/AuthNZ_Postgres) 394 passed, none skipped; AuthNZ unit and federation 3995 passed, 1 skipped (installed aiosqlite has no InterfaceError); tests/UserProfile and tests/Admin 1615 passed, 3 failed (pg_dump not on PATH, backup-restore tests this change does not touch); tests/Docs and tests/lint 663 passed. Test-quality triage, OpenAPI check and shard coverage pass. Bandit is not installed locally and was not run.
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
