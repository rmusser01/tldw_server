---
id: TASK-15685
title: 'Account lock: minors from the PR 3a review'
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15679
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Minor findings of the independent review of PR #3664 (TASK-15679) that were not fixed there. None is exploitable on its own beyond what ADR 104 already lists as a known limit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The take-back's credentials_valid_after is past its own final second, so a session-less token minted in that second by a request that passed its check before the forced lock does not survive (ADR 104 known limit removed)
- [x] #2 Registration, and magic-link auto-registration, refuse an address another account released in the last 7 days, without telling an anonymous caller why
- [x] #3 find_locked_user_by_previous_email no longer scans the users table on every anonymous magic-link request (index on both backends, or a cheaper lookup)
- [x] #4 No lock-mail audit event is written when no mail was sent, or the event says so in a way the security page can show
- [x] #5 An org key and a team key owned by a locked account are each refused, proven by a test per key kind
- [x] #6 A chat actor id made of non-ASCII digits is not read as a user id (locked_actor_error uses an ASCII check), proven by a test
- [x] #7 A take-back counts its look-back from the earliest email change inside the window, not the latest, or ADR 104 says why not
- [x] #8 A cancelled request cannot re-lock a take-back that already won its compare-and-set (the wait for credentials_valid_after moves out of the guarded block)
- [x] #9 The take-back hashes its replacement password before it deletes the SSO links, so the hashing time is not added to the window between the delete and the compare-and-set
- [x] #10 The MFA sign-in test for a locked account fails when the route's own lock check is removed (assert the challenge is not consumed or the code is never verified)
- [x] #11 A token without a session row (a virtual key or an impersonation token) minted after a take-back completed, by a request that passed its lock check before the take-back wrote its fresh lock, is refused when used, proven by a test
- [x] #12 An SSO callback that resolved the account before a take-back swept its SSO links cannot write an identity link after that sweep (guard the write with the lock rule, or write the link only after the session insert), proven by a test
- [x] #13 A test fails when federation_callback takes credential_checked_at after resolve_user_for_login (if not already present)
- [x] #14 On PostgreSQL a password-reset token is redeemed at most once: two concurrent redemptions cannot both apply (today used_at is read before the identity-write guard and the update is unconditional)
- [x] #15 The serving catalog refuses a password_reset_tokens table whose timestamp columns are not timestamptz
- [x] #16 A failed session revoke during a lock, unlock or take-back leaves no working session: the operation fails closed, or a session row created before credentials_valid_after is refused when its token is used
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
From the re-review of the PR 3a fixes (2026-11-27): a persistent error deleting SSO links other than a missing PostgreSQL table (for example insufficient privilege) now blocks every take-back while the newer address can still unlock plainly; decide whether that should alert an administrator. Also: forgot-password response time already tells a known address from an unknown one on a healthy install (one SMTP send against none), which predates the lock.
2026-11-28: criterion 1 was closed by the account-lock follow-up PR (TASK-15681, the commit titled 'an unlock's credentials_valid_after is the second after its own clear'): credentials_valid_after is now the second after both the lock's second and the unlock's own.
Observed while pinning the guard order on PostgreSQL: the first authenticated request after a process start runs a CREATE INDEX on users, which queues behind any open write on that table, a take-back in flight included. Existing behaviour; decide whether that DDL belongs on a request path.
The sign-in refusal for a straddling password sign-in raises before the login error metric and the duration histogram; MFA's refusal goes through its outer handler, which records auth_mfa_login_http_error and the duration histogram; the SSO callback records no login metric on any path.
2026-11-28: criterion 8 was done by the account-lock follow-up PR (TASK-15681): clear_lock waits for credentials_valid_after after its guarded block, so a cancellation during that wait leaves the completed take-back unlocked (test_a_take_back_cancelled_during_its_wait_stays_unlocked).
A sign-in that verified the old password just before an ordinary change-password or reset-password still gets a session: those routes do not move credentials_valid_after. Outside the take-back; noted by the whole-branch review of the follow-up PR.
get_authnz_migrations is at its function-size ceiling (443 of 443) after migration 110; the next AuthNZ migration needs the ratchet baseline raised with a reason, or the registrations moved out of the function.
2026-11-28: criterion 13 is met by the account-lock follow-up PR (TASK-15681): test_federation_callback_whose_account_read_was_followed_by_a_take_back_gets_no_session in tests/AuthNZ_Federation/test_oidc_login_flow.py fails when federation_callback takes credential_checked_at after resolve_user_for_login.
2026-11-28, from the re-review of the follow-up PR's fix round (none blocking): (R1) ADR 104's sentence 'A take-back that fails after it wrote its fresh lock, or gives up, leaves the account locked' also reads as covering a take-back whose request is cancelled during its final wait, which ends unlocked by design; scope it to 'fails before its compare-and-set wins'.
(R2) A take-back or unlock whose request is cancelled during the final wait completes without its AUTH_ACCOUNT_UNLOCKED audit event, because redeem_unlock, the admin route and the console reset write the event after clear_lock returns.
(R3) The one-second bound of the unlock's wait is measured on the wall clock; a backward clock step during the wait extends it. A loop.time() deadline would bound it.
(R4) ADR 104's take-back paragraph and the comment in clear_lock ('nothing that checks the lock after the fresh lock is written can be minted while it runs') over-claim in two cases: during the final wait, when the account is already unlocked, and after a compare-and-set lost to another unlock. A token minted then is older than the final credentials_valid_after, so nothing new leaks.
(R5) test_a_take_back_cancelled_during_its_wait_stays_unlocked fails with DID NOT RAISE when the take-back's compare-and-set crosses a second boundary, and it patches the process-wide asyncio.sleep; make it deterministic (patch the wait helper's clock, or a module-local sleep).
(O1) The follow-up plan's 'Changes during execution' first line still says 'a sign-in in that second is refused once'; the CHANGELOG has the exact wording (password, MFA or SSO; a magic-link sign-in gets tokens that are refused).
2026-11-28, from the clean review of PR #3703: (R5) is fixed there, the cancelled take-back test now patches the wait helper itself. The new criterion above is that review's minor 3: _revoke_sessions logs and swallows a failed revoke, and nothing compares a session's creation time with credentials_valid_after (ADR 104 Known limits lists it).
From the same review: the login logs 'Updated password hash' even when the rehash's compare-and-set matched no row; update_user_password_hash should return whether it wrote, and the log should say 'rehash skipped: the hash changed' otherwise. The login function is 6 lines from its size ceiling (448 of 454).
From the same review, optional: magic-link verify could wait (up to one second) for the stored credentials_valid_after to begin before it mints, as clear_lock does, so a magic-link sign-in made in an unlock's second no longer returns tokens that are refused.
Part a (criteria 5, 6, 7, 9, 10, 11, 12, 16), branch feat/account-lock-15685a. Part b (criteria 2, 3, 4, 14, 15) is the next PR; this task stays In Progress until it lands.
#7, Ruling 1 (decided): both _UPDATE_EMAIL statements keep email_changed_at while previous_email is kept (CASE WHEN previous_email IS NOT NULL AND email_changed_at > now - 7 days THEN email_changed_at ELSE CURRENT_TIMESTAMP END), so the take-back's look-back counts from the chain's first change. Rejected: a first-change column (schema change; get_authnz_migrations at its size ceiling); ADR only. Cost if wrong: every 7-day window read from the column (take-back link and lock mail to the previous address, find_locked_user_by_previous_email, email_recently_released, auth_service) ends 7 days after the chain's first change; a user's own second change no longer extends it.
#9: the take-back hashes its replacement password before it deletes the SSO links (the sweep and the window's key suspension still run before the hash); a hash that fails removes no SSO link.
#16, Ruling 2 (option b): _clear_once revokes the session rows through AuthnzSessionsRepo.revoke_all_sessions_for_user(reason=account_restored) and lets a failure raise, then _revoke_sessions best effort for cache and blacklist; no session manager is built, so the console reset works without the session key file. lock_account keeps swallowing. ADR 104's old known limit (a failed revoke leaving a working session) is closed. Cost if wrong: while the session rows cannot be written an unlock fails: admin unlock 500, an unlock link 500 and spent, reset_admin_password prints that the lock could not be cleared.
#11: verify_jwt_and_fetch_user and authenticate_api_key_user stamp request.state.credential_checked_at before the account read; credential_checked_at(request) returns it as an aware UTC datetime; the self virtual-key, workflows virtual-key and impersonation mints pass it as issued_at, so a token minted by a request checked before a completed take-back is refused by the iat rule.
#12, Ruling 3: FederationProvisioningService.upsert_identity_link(credential_checked_at=) runs assert_identity_write_allowed and upsert_identity(conn=conn) in one transaction (ensure_tables outside); federation_callback answers 401 for a stale credential and 423 for a lock at the link write. Cost if wrong: an SSO callback holds the SQLite write lock (on PostgreSQL the users row) for the link write, and on PostgreSQL its pre-read takes a second pool connection while the link transaction holds one (matters only under pool exhaustion).
#5: an org key and a team key of a locked owner are each refused (parametrized test, both backends). Mutation: dropping 'owner_locked_at is not None or' at api_key_manager.py:912 fails it at test_account_lock_api_keys_sqlite.py:134 with assert (200 == 401) on SQLite and PostgreSQL.
#6: locked_actor_error reads an actor id only when it is ASCII digits (isascii() and isdigit()). Red on the old code: '٧٨' gave assert [78] == [] and '²' raised ValueError at policy.py:339.
#10: test_mfa_sign_in_of_an_account_locked_after_the_password_step_is_423 fails when mfa_login's own assert_account_not_locked block is deleted: assert ['459140'] == [] at test_account_lock_enforcement_sqlite.py:204 (the second factor was verified before the session insert answered 423).
Every new test also runs on PostgreSQL by import into tests/AuthNZ/integration/test_account_lock_postgres.py. Runs: whole directories at 205382fb75 (rebased onto dev b2fcc9e867): AuthNZ_SQLite 860 passed 3 failed, AuthNZ_Unit 1788 passed, AuthNZ_Federation 71, AuthNZ 3560 passed 1 failed, Admin 1168 passed 4 failed, Workflows 2202, UserProfile 565, Discord 39, Slack 27, Docs 213 passed 1 failed, lint 608 passed 19 failed; the 28 failing ids give the same 27 failed and 1 passed with this branch's files put back to dev. After the final-review fix wave: schema module 76, enforcement module 30, the PostgreSQL module whole 77 (none skipped), the workflows unit file 4, docs refresh 34.
Follow-up filed: the API-key half of the in-flight limit (ADR 104 known limit), out of scope by the plan's Bound: TASK-16135.
Definition of Done: Bandit is not installed locally; ruff's S rules report nothing new on the changed application files, and the security gate runs Bandit. Known skips: none in the changed modules; the whole-directory failures are dev's (same ids at dev).
2026-12-08, part b (criteria 2, 3, 4, 14, 15), branch feat/account-lock-15685b:
#14: apply_password_reset spends the token by compare-and-set (UPDATE ... WHERE id = ? AND used_at IS NULL) before the password write and after password validation, and returns whether it claimed the row; the loser answers the existing 400 'This reset token has already been used'. Tests: a SQLite service test (also run on PostgreSQL), a PostgreSQL race of two requests held on the user's row (_until_blocked_by counts waiters in this database), and the fresh-install reset test pins the weak-password answer and a second redemption.
#15: validate_postgres_startup_core refuses a password_reset_tokens table whose expires_at, used_at or created_at is not timestamptz (AUTHNZ_CORE_SCHEMA_NOT_READY); three drift cases in test_postgres_runtime_schema.py.
#3: index idx_users_previous_email_lower on LOWER(previous_email): SQLite migration 112; on PostgreSQL ensure_authnz_core_tables_pg builds it only when to_regclass finds none, after the profile-version advisory lock; not in the serving catalog's required set. Both find_locked_user_by_previous_email and email_recently_released_by_another_user use it (EXPLAIN tests on both backends). magic-link/request's first lookup still scans users: TASK-16142.
Correction to the note above on get_authnz_migrations: it was 439 lines against a 444 ceiling at dev; migration 112 makes it 440, so no baseline raise was needed.
#2: register_user refuses, when created_by is None, an address another account released within the 7-day window (email_recently_released_by_another_user, the email change's window) with DuplicateUserError('email'): /register answers 409 'Username or email already exists.', magic-link auto-registration 401 'Invalid or inactive user' with the link spent (a second verify answers 400 'Invalid magic link token'), SSO provisioning 409; an administrator's creation still succeeds. Test on both backends. A household invite answers 500 here, as for an address in use (predates this task): TASK-16141.
#4: lock_account writes auth.account.lock_email_sent only when a mail went out; auth.account.locked and the response's email_sent are unchanged. test_lock_holds_when_mail_fails asserts the events on both backends.
Runs (head c0efb442eb, rebased onto dev 6147af8570): AuthNZ_SQLite 868 passed, AuthNZ_Unit 1788 passed 1 skipped, AuthNZ_Federation 71, UserProfile 565, AuthNZ 3571 passed 1 failed, Admin 1168 passed 4 failed, Docs 213 passed 1 failed, lint 608 passed 19 failed; every failing id matches the part a pass, which matched dev, except one lint test that passes alone (see the PR). After the fix wave: the edited enforcement test on SQLite and PostgreSQL, docs refresh 34.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Part a (#4419) closed criteria 5, 6, 7, 9, 10, 11, 12 and 16 (1, 8 and 13 by TASK-15681). Part b closed the rest: a password-reset token is spent once by compare-and-set (#14); a PostgreSQL serving start refuses a reset-token table without time zones (#15); the previous-address lookup reads a new index on both backends (#3); self-service account creation refuses an address another account released in the last 7 days, answered as an address in use (#2); no lock-mail audit event without a mail (#4). ADR 104 and the CHANGELOG record both parts. Follow-ups: TASK-16135 (API-key in-flight limit), TASK-16141 (household invite 500), TASK-16142 (magic-link/request's first lookup).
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
