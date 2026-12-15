---
id: TASK-15682
title: 'SQLite: routes that hold a request transaction and write through a second
  connection wait on their own write lock'
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A route that takes Depends(get_db_transaction) holds SQLite's write lock (BEGIN IMMEDIATE) for the whole request. Anything it then writes through another pool connection waits on that lock until busy_timeout, then fails or is swallowed. Found while building the account lock (TASK-15679): reset-password revoked sessions that way and answered 500, or 200 with every session still valid (fixed there by revoking after the commit). The same class remains elsewhere: the admin step-up's admin_reauth_token is not consumed on SQLite, and revoke_all_user_tokens swallows the error and returns 0, so callers cannot tell a failed revoke from nothing to revoke.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every route that takes get_db_transaction and writes through a second connection is listed, with the write it makes
- [x] #2 The admin step-up token is consumed on SQLite, proven by a test that replays it
- [x] #3 revoke_all_user_tokens tells its caller when the revoke failed
- [x] #4 Each listed route is fixed, or its write moved after the commit, with a SQLite test that fails on the old behaviour
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Related, found by the whole-branch review of the account-lock follow-up PR: on SQLite forgot-password for an existing unlocked account now holds the request's write lock (BEGIN IMMEDIATE) across the SMTP send, as magic-link/request and the locked branch already did; a lock or take-back waits behind it for up to the SMTP timeout.
PR 2a (criteria 2 and 3, 2026-12-07):
- Criterion 2: the admin step-up token is recorded with TokenBlacklist.use_once on the caller's connection and passes only when that call inserted the row; AuthnzTokenBlacklistRepo.ensure_schema returns early on SQLite when the table exists. Tests: tests/AuthNZ_SQLite/test_admin_step_up_token_sqlite.py (four routes and set-ups; each replays the token after clearing the in-process cache), tests/AuthNZ/integration/test_admin_step_up_token_postgres.py (three of them and a race test).
- Criterion 3: revoke_all_user_tokens raises TokenRevocationError and takes conn=; reset_password signs out on the request's connection on both backends, so a failed sign-out answers 500 and rolls the reset back. Tests: tests/AuthNZ_SQLite/test_token_revocation_failure_sqlite.py, tests/AuthNZ_SQLite/test_sign_out_everywhere_blacklist_failure_sqlite.py, the extended reset test in tests/AuthNZ/integration/test_account_lock_postgres.py.
- The guard: tests/AuthNZ_SQLite/_second_connection_guard.py, autouse for every test in tests/AuthNZ_SQLite. ADR 104, section "SQLite: one writer per request (TASK-15682)".

The list for criterion 1, as far as runs, probes and reading reach (run = a guard hit or a probe; read = the code read at the lines given). It rests on the 130 functions that take Depends(get_db_transaction), two static passes over their bodies, a review's reading, and a guard run over 21 test directories (Admin, AuthNZ/unit, UserProfile, External_Sources, Audio, STT, Usage, Storage, Billing, Setup, AuthNZ_Unit, AuthNZ_Federation, Privileges, PrivilegeCatalog, RateLimiting, Resource_Governance, Security, Integrations, MCP_Hub, MCP_unified, AudioJobs); the other test directories were not swept. Transactions a service opens itself are traced only for the step-up.
A. A write on a second connection while a transaction is held:
- Admin step-up routes (PUT/DELETE /admin/users/{id}, its reset-password, mfa/require, the session and MFA-disable routes), and the blacklist's lazy set-up: fixed in PR 2a.
- POST /auth/reset-password, the sign-out of every session: fixed in PR 2a.
- POST /api/v1/audio/transcriptions and /translations (run, tests/Audio and tests/Resource_Governance): the request transaction is held for the whole transcription; increment_jobs_started writes audio_usage_daily on another connection (core/Usage/audio_quota.py:693, and on first use its CREATE TABLEs at :273, :284), the error swallowed by the route. Read only: _consume_daily_minutes, retain_stt_audio_artifact, record_cost_units_for_entity, the enforcer's check_limit. PR 2b: the routes stop taking the request transaction.
- POST /api/v1/invites/redeem (run, probe): a non-member's redemption of a valid invite answers 503 busy after the busy timeout, every time: validate_invite's get_invite_by_code opens its own pool.transaction() (repos/org_invites_repo.py:155) before redeem_invite's own. No invite can be redeemed on SQLite. PR 2b: the route stops taking the request transaction.
- Connectors import and sync, the provider webhook callback, POST /api/v1/email/sources/{id}/sync (read): create_import_job opens pool.transaction() twice on the AuthNZ pool (connectors_service.py, create_import_job). PR 2b.
- Eleven connectors routes and two email routes that declare db before principal, and get_org_policy_from_principal (read): authentication's update_last_activity and API-key increment_usage write on another connection while the transaction is open, both swallowing the error. A probe of GET /api/v1/connectors/accounts answered 404 (the router is not mounted in the test fixture), so this stays by reading. PR 2b.
- revoke_all_user_tokens on a sessions table from before the revocation columns: its ALTER TABLE runs on its own connection. Legacy schema only; no fix.
B. The write lock held across a network call (read): forgot-password (the reset mail, and resend_unlock_link for a locked account); magic-link/request, resend-verification, admin/reauth/request (the mail); connectors authorize, callback, browse and source creation (the provider's API). PR 2b.
C. Seen and not on the list: list_secrets_for_manager (org_provider_secrets_repo.py:679) takes the write lock (BEGIN IMMEDIATE) to list secrets; PR 2b may make it a read-only transaction. Since dev 1e8841d06a, admin_registration's create_registration_code takes Depends(get_db_transaction, scope="function"), which ends the transaction before the response: a model for the routes that only read.
Follow-ups found by reading on the way: TASK-16070, TASK-16071, TASK-16072.
PR 2b (criteria 1 and 4, 2026-12-07): every row of the route list is fixed or named in a follow-up. Pattern 1 (no request transaction: get_login_db_connection, or no connection), pattern 3 (after the commit); no route needed conn=.
- A5 POST /audio/transcriptions and /translations take no connection (the STT policy is read through the pool). Test: tests/AuthNZ_SQLite/test_transcription_write_lock_sqlite.py; PostgreSQL: tests/Audio/test_transcription_postgres_runtime.py.
- A6 POST /invites/redeem takes get_login_db_connection. Test: tests/AuthNZ_SQLite/test_invite_redeem_sqlite.py.
- B1 forgot-password sends the reset mail and the unlock mail after the commit (defer_until_after_commit); B2 magic-link request, resend-verification and the admin reauth request take get_login_db_connection. Test: tests/AuthNZ_SQLite/test_auth_mail_write_lock_sqlite.py (the stubbed send asks the guard's holds_write_transaction()).
- A7, A8, B3: eleven connectors routes, the two email source routes and get_org_policy_from_principal take get_login_db_connection; import_source takes no connection; the two admin policy routes keep the request transaction. Tests: tests/AuthNZ_SQLite/test_connector_routes_write_lock_sqlite.py; tests/AuthNZ_Unit/test_route_dependency_order.py walks every route the app serves under pytest, plus the connectors and audio routers it does not mount (not the workflows, scheduler and persona routers) so none opens the request transaction before authenticating.
- Ruling 9: on SQLite a second pool.transaction() opened by the task that holds a write transaction on the same file fails at once with DatabaseLockError and one error line naming the caller. Tests: tests/AuthNZ_SQLite/test_second_connection_guard_sqlite.py; tests/AuthNZ_Unit/test_auth_refresh_sqlite_connection_scope.py keeps a real competing writer.
- The sign-in lockout test for TASK-16024: tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py::test_sign_in_locks_after_five_wrong_passwords.
- PostgreSQL: the new route tests also run on PostgreSQL by import, tests/AuthNZ/integration/test_second_connection_routes_postgres.py.
- Not changed: A9 (legacy schema only); list_secrets_for_manager (its write transaction is deliberate, FOR UPDATE on PostgreSQL). Follow-ups: TASK-16076 (PostgreSQL deadlock between two administrators), TASK-16126 (the connectors table check writes on every call), TASK-16127 (a Resource Governor daily cap on the auth routes is not enforced on SQLite).
Security scan: ruff S rules on the 7 changed application files, no new finding; Bandit is not installed locally (the CI security gate runs it).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Two pull requests. 2a (#4414): the admin step-up token is used once on SQLite (recorded on the caller's connection), the password reset and its sign-out are one transaction, and an autouse guard in tests/AuthNZ_SQLite fails any test that writes on a second connection while its task holds a pool write transaction. 2b: the routes of the route list stop holding the request transaction (or send their mail after the commit), a test walks the routes served under pytest, plus the connectors and audio routers, so none opens the request transaction before authenticating, and on SQLite a second pool.transaction() in the holding task fails at once with one error line instead of after the busy timeout. ADR 104, section "SQLite: one writer per request", records the rule, what changed and what remains (TASK-16076, TASK-16126, TASK-16127).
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
