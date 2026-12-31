---
id: TASK-17902
title: 'Remediate retro Important findings for AuthNZ and Sharing (#4803 #4792 #4790
  #4789 #4785 #4782 #4780 #4768)'
status: Done
labels:
- retro-fix
- authnz
- sharing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 9 Important retroactive code-review findings across PRs #4803, #4792, #4790, #4789, #4785, #4782, #4780, and #4768. ADR required: no (bugfixes and concurrency/error-handling hardening within existing AuthNZ and Sharing boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 oidc_metadata.py preserves unexpired cached JWKS on failed forced refresh and applies refresh_after cooldown on failure (#4803)
- [x] #2 auth_governor.py does not swallow ValueError for foreign/mismatched limits under fail-open mode (#4792)
- [x] #3 DatabasePool.close() clears SQLite path metadata and data_subject_request_schema.ensure() checks pool._initialized and avoids N-way serial retry amplification on setup failure (#4790)
- [x] #4 reset_admin_password.py initializes TokenBlacklist before opening the write transaction / UPDATE users (#4789)
- [x] #5 test_session_cap_postgres.py generates passwords passing PasswordService strength rules deterministically (#4785)
- [x] #6 endpoints/auth.py _build_scope_claims catches MembershipReadError cleanly instead of unhandled 500 (#4782)
- [x] #7 Prompt Studio jobs_worker treats transient RBAC 503 unavailability as retryable instead of permanent failure (#4780)
- [x] #8 Sharing unified_share_audit.py initializes compatibility state before marking _initialized=True and recovers after transient init failure (#4768)
- [x] #9 Targeted tests, ruff/mypy ratchets, suppression guard, and full bandit -q pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (36133368) addressed: fixed MembershipReadError() zero-arg construction in test_build_scope_claims_catches_membership_read_error, serialized UnifiedShareAuditWriter.stop() behind _get_init_lock(), narrowed OIDCMetadataCache._load to except Exception with monotonic cooldown recovery test, added DSR schema leader-cancellation recovery test, and exercised real is_key_over_budget(limits={'id': 99}) under AUTH_BUDGET_FAIL_OPEN=1. Verification: pytest 29 passed, ruff/mypy ratchets 0 new, suppression guard pass, Bandit 0 new.
Neon review fixes: moved list_active_scope_memberships_for_user monkeypatch to home module tldw_Server_API.app.core.AuthNZ.orgs_teams (0 endpoint monkeypatches), combined _ready=True and _inflight=None under one lock in DataSubjectRequestSchema.ensure(). Verified pytest, 0 endpoint patches, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 9 Important retroactive findings across PRs #4803, #4792, #4790, #4789, #4785, #4782, #4780, and #4768: preserved unexpired JWKS and applied refresh_after cooldown on failed forced refresh in OIDCMetadataCache; stopped AuthGovernor.check_llm_budget_for_api_key from failing open on ValueError; cleared SQLite path metadata in DatabasePool.close() and guarded pool._initialized + coalesced non-cancellation failures without N-way retry amplification in DataSubjectRequestSchema.ensure(); initialized TokenBlacklist before opening the write transaction in reset_admin_password.py; switched test_session_cap_postgres.py to PasswordService().generate_secure_password(); caught MembershipReadError in auth._build_scope_claims; mapped HTTP 503 RBAC outages as retryable in Prompt Studio _bounded_optimization_error; serialized UnifiedShareAuditWriter.initialize() before setting _initialized=True with clean transient-failure recovery. ADR required: no. Verified: 32/32 tests pass, ruff & mypy ratchets 0 new findings, suppression guard PASS, full bandit -q 0 new findings, EOF PASS.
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
