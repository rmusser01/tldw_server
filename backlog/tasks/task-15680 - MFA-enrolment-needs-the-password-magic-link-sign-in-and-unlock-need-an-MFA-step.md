---
id: TASK-15680
title: MFA enrolment needs the password; magic-link sign-in and unlock need an MFA
  step
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15679
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up of Q6 of the account lock plan: an intruder can enrol MFA before a lock, and magic-link sign-in and unlock carry no MFA step. Close both.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 MFA enrolment requires the current password
- [x] #2 Magic-link sign-in and a plain unlock require the MFA code when the account has MFA on; a take-back link turns MFA off instead (owner decision, 2026-11-29)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15672 on 2026-11-27: open PR #3655 took that id meanwhile.
2026-11-30: criterion 2 reworded after the owner's answer of 2026-11-29: a take-back on an account with MFA on skips the MFA step and clears the MFA enrolment, because the authenticator may be the intruder's. A lost authenticator (coordinator ruling): a backup code, an administrator (security-unlock, then mfa/disable), or reset_admin_password --disable-mfa. Not built here: TASK-15900 (the WebUI's password sign-in and link-token field have no MFA step) and TASK-15901 (SSO sign-in has no MFA step).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
POST /auth/mfa/verify needs current_password (403 current_password_required or current_password_invalid), checked on one transaction with the identity-write guard and the MFA write. POST /auth/magic-link/verify takes mfa_token: for an account with MFA on and a link that is not a take-back it answers 401 mfa_required or mfa_invalid with the link unspent, and 503 when MFA cannot be read; a spent link is answered as used before any code is looked at. A take-back asks for no code, turns MFA off and fails closed when it cannot. The console reset gains --disable-mfa. The WebUI's link page asks for the code; the mail, the page and the notices say what a take-back does with two-factor authentication.
Tests: Local runs (CI on a pull request to dev runs no test suite). On the pushed code: the two account-lock SQLite files 99 passed; the PostgreSQL lock module 68 passed; the PostgreSQL set of 8 files 98 passed, with 1 fixture error in the setup of the session's first test (TASK-15684); tests/lint and tests/Docs 804 passed; Watchlists, Collections, Claims, Notifications, Workflows, Utils and Services 7915 passed and 43 skipped, with 2 failures and 4 teardown errors in tests this change does not touch, which pass when their files run alone. On the head before the last rebase (it brought 8 lines of application code from dev) and the last commit (tests and records only): tests/AuthNZ_SQLite 802 passed and 1 stale test failed, since fixed; tests/Jobs 2554 passed on SQLite and 4146 on PostgreSQL with RUN_JOBS=1; 9 more test files that name the changed code 337 passed; AuthNZ unit and Admin 4931 passed, and the failures there were dev's own (34 fixed on dev since, 6 fail the same way on plain dev); frontend 7394 passed in the shared UI and 431 in the web app. The pull request lists every run and its comparison with plain dev.
Documentation: ADR 104 (MFA on emailed links, Known limits), the AuthNZ API guide (MFA section, four error codes), the integration guide's enrolment examples, the WebUI user guide, the CHANGELOG.
Known skips: not checked on a running server (the eleventh wrong code inside a minute answering 429; what a WebSub hub does with a 503; the WebUI link page in a browser). Bandit is not installed locally; ruff's S rules on the touched application files report nothing on a line this change added or changed. Follow-ups TASK-15900 and TASK-15901.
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
