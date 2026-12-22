---
id: TASK-16023
title: A self-service email change to an address another account holds answers 500
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PUT /users/me and PATCH /users/me/profile (v1 and v2) with the right password and an address that another account already holds fail on the unique constraint of users.email; the violation is not handled and the answer is a 500. A 409 that says the address is taken would tell any signed-in user which addresses are registered, so the answer is a product choice: for example the same refusal as email_recently_released, or a generic 'this address cannot be used'. Found by reading the code during the plan review of TASK-15641 and not reproduced by a test: the first step of this task is a test that shows it. The email-change cap does not count such a failed change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test pins what PUT /users/me, PATCH /users/me/profile (v1 and v2), PUT /admin/users/{id} (own id and another's) and PATCH /admin/users/{id}/profile (another user) answer when another account holds the new address, in any letter case; on the parent commit the unique violation answered 500, and an address in another letter case was accepted.
- [x] #2 The owner decided (2026-12-11): 409, error_code email_in_use, "This address is already used by another account."
- [x] #3 The routes answer with that refusal instead of a 500, on SQLite and PostgreSQL, and a test pins it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Owner decision 2026-12-11: 409 email_in_use. The refusal comes only after the account's own right password, and /register with open registration (and the old 500) already told a taken address from a free one, so it reveals nothing new. A refused change is not counted by the email-change cap (the 2026-12-03 rule). The coordinator included PUT /admin/users/{id} (ruling on review I1) and PATCH /admin/users/{id}/profile of another user (revision 2), each answering with its self-service sibling's body. The bulk admin route stays at update_failed. The PostgreSQL-only race between the read and the write is an ADR 104 known limit.
ADR required: no. ADR 104 records these behaviours and is amended in place.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Commits 1d241bd432 (the refusal and its tests), e006d32719 (final-review fixes) and fdf2467654 (docs wording). The new address is checked case-insensitively against every other account before the write and refused with 409 email_in_use on every route above. Tests: test_email_change_to_an_address_in_use_is_refused_on_every_route, test_admin_email_change_to_an_address_in_use_answers_409 and test_admin_profile_patch_to_an_address_in_use_answers_409 (test_identity_write_limits_sqlite.py and _postgres.py), test_address_in_use_is_refused_in_any_letter_case (test_account_lock_schema_sqlite.py and test_account_lock_postgres.py), test_email_change_for_another_user_to_an_address_in_use_stops_before_the_executor (UserProfile). Local SQLite and PostgreSQL runs are in the PR body. DoD #4: Bandit, 0 new findings, and ruff S (the one new S608 in user_profile_writes.py builds placeholders only).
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
