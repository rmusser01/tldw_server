---
id: TASK-15685
title: 'Account lock: minors from the PR 3a review'
status: To Do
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
- [ ] #2 Registration, and magic-link auto-registration, refuse an address another account released in the last 7 days, without telling an anonymous caller why
- [ ] #3 find_locked_user_by_previous_email no longer scans the users table on every anonymous magic-link request (index on both backends, or a cheaper lookup)
- [ ] #4 No lock-mail audit event is written when no mail was sent, or the event says so in a way the security page can show
- [ ] #5 An org key and a team key owned by a locked account are each refused, proven by a test per key kind
- [ ] #6 A chat actor id made of non-ASCII digits is not read as a user id (locked_actor_error uses an ASCII check), proven by a test
- [ ] #7 A take-back counts its look-back from the earliest email change inside the window, not the latest, or ADR 104 says why not
- [x] #8 A cancelled request cannot re-lock a take-back that already won its compare-and-set (the wait for credentials_valid_after moves out of the guarded block)
- [ ] #9 The take-back hashes its replacement password before it deletes the SSO links, so the hashing time is not added to the window between the delete and the compare-and-set
- [ ] #10 The MFA sign-in test for a locked account fails when the route's own lock check is removed (assert the challenge is not consumed or the code is never verified)
- [ ] #11 A token without a session row (a virtual key or an impersonation token) minted after a take-back completed, by a request that passed its lock check before the take-back wrote its fresh lock, is refused when used, proven by a test
- [ ] #12 An SSO callback that resolved the account before a take-back swept its SSO links cannot write an identity link after that sweep (guard the write with the lock rule, or write the link only after the session insert), proven by a test
- [x] #13 A test fails when federation_callback takes credential_checked_at after resolve_user_for_login (if not already present)
- [ ] #14 On PostgreSQL a password-reset token is redeemed at most once: two concurrent redemptions cannot both apply (today used_at is read before the identity-write guard and the update is unconditional)
- [ ] #15 The serving catalog refuses a password_reset_tokens table whose timestamp columns are not timestamptz
- [ ] #16 A failed session revoke during a lock, unlock or take-back leaves no working session: the operation fails closed, or a session row created before credentials_valid_after is refused when its token is used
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
