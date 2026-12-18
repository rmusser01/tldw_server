---
id: TASK-16138
title: Remediate remaining Wave 1 and Wave 2 Qodo bugs across backend, LSP tests,
  Quiz baseline, and extension
status: Done
labels:
- qodo
- bugfix
- backend
- extension
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address remaining open Qodo findings from Wave 1 (PR #2421 #3 pytest markers; PR #4399/#4402 3 stale Quiz baseline rows) and all 7 open bugs from Wave 2 (PR #3424 #1/#2 extension sidepanel retry & clipper menu recovery; PR #3421 #3 middleware test ENABLE_SECURITY_HEADERS handling; PR #3419 #4 SQLite RBAC explicit commits inside get_db_transaction; PR #3418 #6 CLI health audit pool leak; PR #3423 #3/#4 router quota refusal 503 & config snapshot consistency). ADR assessment: No new ADR required; bug fixes preserving existing architecture contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 LSP unit tests carry explicit pytest category markers and 3 stale Quiz baseline entries are removed
- [x] #2 Extension sidepanel broadcaster retries after failed opens and background-init recovers clipper context menu on same-URL reconnection
- [x] #3 Middleware stack test handles ENABLE_SECURITY_HEADERS cleanly; RBAC service defers SQLite commit to get_db_transaction; CLI health command cleans up UnifiedAuditService
- [x] #4 Auto-router preserves original quota refusal (402, never 503 on re-check) and uses one consistent config snapshot for credential resolution and billing classification
- [x] #5 Targeted pytest, extension tests, and Bandit security scan pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated Wave 1 remaining items (PR #2421 #3 pytest markers across LSP tests; PR #4399/#4402 3 stale Quiz baseline rows removed) and all 7 open bugs from Wave 2 (PR #3424 #1/#2 extension sidepanel retry & same-URL clipper menu recovery; PR #3421 #3 middleware test ENABLE_SECURITY_HEADERS handling; PR #3419 #4 SQLite RBAC deferred commit inside get_db_transaction; PR #3418 #6 CLI health UnifiedAuditService inline_io + stop cleanup; PR #3423 #3/#4/#2 auto-router preserved 402 quota refusal + single off-loop config snapshot). Verified: 268 backend pytest tests passed (5 opt-in skipped), 28 extension Vitest tests passed, design-system verifier 0 stale Quiz entries, 0 Bandit findings.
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
