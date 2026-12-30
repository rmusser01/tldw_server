---
id: TASK-18662
title: Consolidate 6 conflicting Security AuthNZ Core PRs (5694 5809 5814 5817 5958
  5968)
status: In Progress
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
- [ ] #1 All 6 PRs merged cleanly onto origin/dev with conflicts and cross-PR seams resolved
- [ ] #2 OpenAPI fingerprint regenerated and paths.d.ts verified
- [ ] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, backlog format ratchet) pass with 0 new findings
- [ ] #4 Targeted AuthNZ, Federation, Guardian, Admin, Jobs, UserProfile, and Workflows pytest suites pass
- [ ] #5 Pre-push code review passes with all Critical/Important findings remediated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
