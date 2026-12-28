---
id: TASK-17963
title: Phase 2 launch controls for database isolation, route authorization and usage
status: Done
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
- [x] #5 Run tests and document deployment and residual risk
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: IMPLEMENTATION_PLAN_launch_controls_phase2.md. ADR check: follow ADR-064, ADR-067, ADR-083 and ADR-056, with no new self-hosted default.
Owner chose explicitly admin-assigned limits only. ADR required: no, existing profile/usage/provider rules govern. No blanket default. Starting isolation and route coverage.
Stage 1 and 2. PostgreSQL render RLS and restrictive role checks passed (4), RLS ratchet passed with 343 unchanged baseline. Research passed (33), removed 78 routes from the baseline. Live route check flags an unrelated uncommitted media stream with inline signed-token validation, its contract test passed. Resend policy, IP and email throttles and startup checks passed (110). Bandit reported existing auth constants and test asserts only. Plan IMPLEMENTATION_PLAN_launch_controls_phase2.md.
Stage 3. limits.llm_calls_per_day is an opt-in platform admin assignment. The production Compose app enables quota checks, with no default cap. Count server-funded outer dispatch attempts across ChatProvider, native Messages and MCP. Fail closed on daily reservation errors. The PostgreSQL cold-start concurrency test exposed a catalog race, fixed by acquiring the ledger migration lock before DDL. Authenticated caller binding now survives native dispatch. 331 quota, ledger, profile and MCP checks, 4 Messages tests and PostgreSQL last-slot test passed. Docs/Operations/Usage_Quotas.md and app/core/Resource_Governance/README.md describe activation. Follow-up resend checks require the strict shipped policies.
Stage 4. Enforce trusted Jobs owner and scoped receipt reads for render retries. Verification across the phase, excluding repeated tests: 331 usage/profile/MCP/ledger, 4 native Messages, 1 PostgreSQL admission, 106 governance/resend, 13 AuthNZ, 33 research, 4 restricted PostgreSQL render, 1 media contract, 22 RLS guard and 72 render job cases passed. All 17 sandbox-skipped render cases passed via the PostgreSQL fixture. Rechecked 5 PostgreSQL migration/deletion cases plus all 55 non-PostgreSQL render cases after the worker change. Bandit and Ruff comparison against 8879b4807a7 found no new production findings. Existing warnings remain. Diff check clean. RLS ratchet passed. Route ratchet exact at 130 exceptions in isolated Phase 2 tree. Working tree adds an unrelated inline-token stream. Full suite and live deployment untested. Production needs owner bootstrap, shared governor and hash secret across workers, and admin quota assignments. Existing 343-table baseline and 130 route exceptions still need separate review. Temporary plan retired per repository workflow.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Protected research routes, render receipts and queue owner binding. Added admin-only daily call admission and strict per-IP and per-recipient verification controls. See Docs/Operations/Usage_Quotas.md and tldw_Server_API/app/core/Resource_Governance/README.md for deployment.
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
