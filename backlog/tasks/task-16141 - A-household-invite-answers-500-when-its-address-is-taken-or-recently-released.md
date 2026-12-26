---
id: TASK-16141
title: A household invite answers 500 when its address is taken or recently released
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The household invite accept path (family_wizard.py, the register_user call near :357) has no handler for DuplicateUserError, so an invite whose address is already in use, or was released by another account in the last 7 days (TASK-15685 #2), answers 500 instead of a 409. Predates TASK-15685; found by its part b whole-branch review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A household invite whose address is in use or recently released answers 409 with the same detail as /register, proven by a SQLite and a PostgreSQL test
- [x] #2 No other invite outcome changes, except the route's other registration refusals, which answer what /register answers instead of 500: 400 "Password does not meet requirements.", 400 "Invalid registration code." and 400 "Registration failed." (registration closed or another registration error); one test pins each on SQLite and PostgreSQL and the invite stays redeemable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The scope was widened by the burn-down ledger's PR D line to every RegistrationError on accept/register. Closed registration or required registration codes still close household invites (plan Ruling 3). Rebased over dev's invite-registration rewrite (TASK-15721.1386): the refusal releases the identity binding only on an unambiguous first attempt.
ADR required: no. ADR 104 records these behaviours and is amended in place.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Commits 68e9aece95, e006d32719 and 905a8e8f88 (dev's invite transition test now expects the 409). accept/register maps DuplicateUserError to 409 "Username or email already exists.", WeakPasswordError to 400 "Password does not meet requirements.", InvalidRegistrationCodeError to 400 "Invalid registration code." and any other RegistrationError to 400 "Registration failed." (logged at warning), as /register does. Test: test_household_invite_answers_registration_refusals_as_register_does (test_account_lock_enforcement_sqlite.py and test_account_lock_postgres.py): an address in use and a recently released one, a weak password, a missing code and closed registration; the invite stays ready and no account is created. Local SQLite and PostgreSQL runs are in the PR body. DoD #4: Bandit, 0 new findings, and ruff S (the one new S608 in user_profile_writes.py builds placeholders only).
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
