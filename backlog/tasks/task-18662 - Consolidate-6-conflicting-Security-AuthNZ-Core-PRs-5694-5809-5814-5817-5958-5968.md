---
id: TASK-18662
title: Consolidate 6 conflicting Security AuthNZ Core PRs (5694 5809 5814 5817 5958
  5968)
status: Done
labels:
- security
- authnz
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 2 Security/AuthNZ Core rollup consolidating 6 conflicting PRs onto origin/dev: #5694 (MFA for SSO sign-in, fail-closed MFA reads, verified-email SSO linking, enforced require_mfa), #5817 (authoritative MFA decision & atomic signed session publication), #5809 (one-time admin invitations & keep invite codes out of audits), #5814 (force password replacement before sign-in & revoke sessions on admin reset), #5958 (409 for email change to address in use & household invite registration refusals), and #5968 (API key writes lock guard, webhook retries hold on failed lookup, job owner validation & magic-link adoption fix). ADR required: no — preserves ADR-104 and ADR-339 updates from constituent PRs with no new durable architecture decision introduced by the rollup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 6 PRs merged cleanly onto origin/dev with conflicts and cross-PR seams resolved
- [x] #2 OpenAPI fingerprint regenerated and paths.d.ts verified
- [x] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, backlog format ratchet) pass with 0 new findings
- [x] #4 Targeted AuthNZ, Federation, Guardian, Admin, Jobs, UserProfile, and Workflows pytest suites pass
- [x] #5 Pre-push code review passes with all Critical/Important findings remediated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification: guard_python_suppressions_and_todos passed; ruff diff-ratchet 67 files / 0 new; mypy diff-ratchet 34 files / 0 new; static_lint_suite 117/117; Bandit 0 new findings across 34 touched Python app files; OpenAPI fingerprint + paths.d.ts check OK; backlog format ratchet 4/4; Admin/Guardian/Jobs/Services/UserProfile/Workflows pytest 239 passed, 18 Postgres-skipped; AuthNZ/Federation pytest 358 passed + all 3 cross-PR fixes verified (9/9 identity_provider_admin_api, 1/1 repeated admin reset, 6/6 OIDC email_verified) + review-fix regression suite passed (2/2 admin_reset_policy racing & take-back, 2/2 OIDC forced-reset, 29/29 provisioning_service). Pre-push code review (29e4b192) remediated 2 Critical, 1 Important, and 3 Minor findings in a6fcc554929 and signed off Ready to push: Yes.
Code review follow-up: merged origin/dev (resolved family_wizard.py and test_household_invite_transitions.py preserving dev's retry-resume and RegistrationDisabledError handling), extracted helpers from RegistrationService.register_user (now 284<=300 lines), replaced endpoints/auth.py monkeypatch in test_admin_reset_policy.py with direct services.auth_service patch, removed duplicate test F811 in test_auth_endpoints_extended.py and 7 duplicate email_verified keys + I001 in federation tests, normalized email + constant-time token comparison in admin_system_ops_service.registration_invitation_role, and synced Docs/Published/ADR/{339-admin-password-change-challenge.md,README.md}. Verified: 92+ tests passed, guard=0, ruff=0 new, test F811/F601/I001=0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 6 conflicting Security / AuthNZ Core PRs (#5694, #5817, #5809, #5814, #5958, #5968) onto origin/dev, resolved all merge conflicts and cross-PR integration seams (including SSO callback + force_password_change refusal, magic-link StaleCredentialError handling + take-back clearing stale force_password_change, email_claim_trusted dry-run check, and password-history repeated-reset test), regenerated OpenAPI fingerprint, and verified all static ratchets and targeted test suites. ADR required: no — preserves ADR-104 and ADR-339 updates from constituent PRs.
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
