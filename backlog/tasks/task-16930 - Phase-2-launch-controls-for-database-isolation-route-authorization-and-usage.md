---
id: TASK-16930
title: Phase 2 launch controls for database isolation, route authorization and usage
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve isolation and authorization gaps from the launch review, enforce admin-assigned daily AI call limits, and harden verification resend throttling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Protect render removal receipts and account for SQLite-only ledgers
- [x] #2 Authorize protected routes and verify route coverage
- [x] #3 Enforce only assigned server-funded daily call limits with atomic accounting
- [x] #4 Fail closed on failed verification throttle checks and limit by recipient
- [ ] #5 Run tests and document deployment and residual risk
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: IMPLEMENTATION_PLAN_launch_controls_phase2.md. ADR check: follow ADR-064, ADR-067, ADR-083 and ADR-056, with no new self-hosted default.
Owner chose explicitly admin-assigned limits only. ADR required: no, existing profile/usage/provider rules govern. No blanket default. Starting isolation and route coverage.
Stage 1 and 2. PostgreSQL render RLS and restrictive role checks passed (4), RLS ratchet passed with 343 unchanged baseline. Research passed (33), removed 78 routes from the baseline. Live route check flags an unrelated uncommitted media stream with inline signed-token validation, its contract test passed. Resend policy, IP and email throttles and startup checks passed (110). Bandit reported existing auth constants and test asserts only. Plan IMPLEMENTATION_PLAN_launch_controls_phase2.md.
Stage 3. limits.llm_calls_per_day is an opt-in platform admin assignment. The production Compose app enables quota checks, with no default cap. Count server-funded outer dispatch attempts across ChatProvider, native Messages and MCP. Fail closed on daily reservation errors. The PostgreSQL cold-start concurrency test exposed a catalog race, fixed by acquiring the ledger migration lock before DDL. Authenticated caller binding now survives native dispatch. 331 quota, ledger, profile and MCP checks, 4 Messages tests and PostgreSQL last-slot test passed. Docs/Operations/Usage_Quotas.md and app/core/Resource_Governance/README.md describe activation. Follow-up resend checks require the strict shipped policies.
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
