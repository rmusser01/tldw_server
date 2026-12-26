---
id: TASK-16135
title: An API key created by a request checked before a take-back, committed after
  its last sweep, survives it
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR 104 known limit (the API-key half of the in-flight limit, out of scope for TASK-15685 part a by its Bound): a request whose lock check passed while the intruder's newer address had unlocked can create an API key that commits after the winning take-back's last sweep; the key survives because keys carry no issue time to compare with credentials_valid_after. TASK-15685 part a closed the SSO-link half by writing the link under the identity-write guard (assert_identity_write_allowed with the request's credential_checked_at).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR 104's known limit for API keys is removed or narrowed to what remains
- [x] #2 An API key created, rotated or restored by a request whose lock check preceded a completed take-back is refused at the write, on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Credential-path survey (plan Ruling 4): virtual-key JWTs (auth.py:1607, workflows.py:1648) and impersonation carry the request's check time as iat, so they are refused when used; refresh is covered by the session row's compare-and-set (session_manager.py:1536); the capped session insert is guarded (sessions_repo.py:258-264); password-reset tokens by the reset route's guard (auth.py:2863-2868); media stream tokens redeem through get_request_user; bootstrap, registration and upsert_primary_key mint only for fresh or single-user accounts; admin_service.update_api_key_metadata writes rate_limit and allowed_ips only. Service tokens, MCP demo tokens and Telegram pairing stay ADR 104 known limits. Three more paths mint no API key: core/Workflows/scheduled_credentials.py:50 (scheduled-run virtual access JWTs, refused by iat; the owner's block is checked at :46), admin_e2e_support_service.py:835 (a test-support access token) and mcp_unified_endpoint.py:1864 (refresh rotation, covered by the refresh compare-and-set and the MCP demo-token limit). The two revive-capable repo helpers with no caller, AuthnzApiKeysRepo.rollback_key_rotation and restore_revoked_api_key, are deleted.
Behaviour change: an administrator creating, rotating or giving a virtual key to a locked account now gets 423 (409 when rotating an already suspended key, from the pre-read before the guard); before, the key was created, refused while the lock lasted and suspended at the unlock. Known limit kept (ADR 104): an API key older than the take-back's window survives it; a request made with such a key during the race is refused once with 401 and a retry succeeds.
ADR required: no (ADR 104 amended in place).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Commits c9ccc6fffa (the guard and its tests) and a2ee58d54f (final-review fixes). account_lock.assert_key_write_allowed runs first in the transactions of create_api_key, create_virtual_key, rotate_api_key and unsuspend_api_key: a locked account gets 423, a credential checked before a completed take-back gets 401 Could not validate credentials with WWW-Authenticate: Bearer. User routes pass the request's check time; administrator routes pass it only for the caller's own account. Tests: test_a_key_write_checked_before_a_take_back_is_refused (5 cases) and test_an_administrator_cannot_give_a_locked_user_a_key (test_account_lock_api_keys_sqlite.py, imported by test_account_lock_postgres.py), test_take_back_waits_for_an_in_flight_key_write_and_then_suspends_the_key_pg, and the other-account pin in test_admin_api_keys_service_backend_selection.py. Local SQLite and PostgreSQL runs are in the PR body. DoD #4: Bandit on the touched app files, 0 new findings: the 11 Low findings in auth.py (B105 message strings, B106 token-type literals) are on dev too; CI's security lane blocks only HIGH/CRITICAL.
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
