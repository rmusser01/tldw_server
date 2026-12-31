---
id: TASK-18663
title: Consolidate 10 conflicting Sandbox Hardening and Resilience PRs (6039 5927
  5793 5635 5634 5621 5397 4802 4763 4757)
status: Done
labels:
- sandbox
- security
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 3 Sandbox Hardening & Resilience rollup consolidating 10 conflicting PRs onto origin/dev: #5397 (serialize admission & fence worker results after cancellation, ADR-330), #5621 (expire abandoned runs after restart & lease queued work), #5634 (publish artifacts & reconcile usage under one owner lock), #4763 (aggregate Sandbox usage per requested owner page), #4757 (finish short writes before publishing workspace uploads), #4802 (bound inline files & decode once), #5793 (nested workspace creation & bounded archive uploads), #5635 (keep runs and snapshots off the API event loop), #5927 (check Postgres idempotency timestamp windows), and #6039 (retroactive Sandbox resilience Important findings). ADR required: no — preserves ADR-330 from #5397 with no new durable architecture decision introduced by the rollup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 10 Sandbox PRs merged cleanly onto origin/dev with conflicts and cross-PR seams resolved
- [x] #2 OpenAPI fingerprint and paths.d.ts verified
- [x] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, backlog format ratchet) pass with 0 new findings
- [x] #4 Sandbox pytest suite, MCP sandbox tests, and tldw-agent Go -race tests pass
- [x] #5 Pre-push code review passes with all Critical/Important findings remediated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification: guard_python_suppressions_and_todos passed; ruff diff-ratchet 35 files / 0 new; mypy diff-ratchet 18 files / 0 new; static_lint_suite 117/117; Bandit 0 findings across 18 touched Python app files; OpenAPI fingerprint regenerated + paths.d.ts OK; backlog format ratchet 4/4; Go tldw-agent -race tests passed (1.776s); full Sandbox + MCP sandbox pytest run exercised 1,458 tests and caught 2 cross-PR seams (SQLite volume index DDL before column backfill, archive short-write OSError handling), both fixed and re-verified (117 passed, 32 Postgres-skipped across all 7 affected suites; 30/30 test_workspace_archive_limits; 12/12 test_upload_short_writes; 9/9 test_sandbox_resilience_retro_fixes; 5/5 test_volume_provisioning). Pre-push code review (b2e26c15) remediated 1 Critical (Python 3.12 vs 3.13+ ZIP64 EOCD offset), 2 Important (SandboxAdmissionDB vs Sandbox_Queue_DB lock-order & timestamp alignment; AnyIO CancelScope shield on archive cancellation drain), and 2 Minor findings in 500183a4f1d and signed off Ready to push: Yes.
Code review follow-up: routed SANDBOX_PUBLIC_HEALTH_CACHE_TTL_SEC, SANDBOX_ARCHIVE_MAX_ENTRIES, and SANDBOX_ARCHIVE_MAX_METADATA_BYTES through core/config_sections/sandbox.py and documented all 3 in Docs/Operations/Env_Vars.md + Docs/Published/Env_Vars.md; synced Docs/Published/ADR/{330-sandbox-run-lifecycle.md,README.md}; replaced global _SANDBOX_HEALTH_PUBLIC_CACHE with mutable dict container; moved archive sync staging helpers to core/Sandbox/workspace_archives.py and eliminated all 6 new endpoint monkeypatches on endpoints/sandbox.py; cleared both TQT stub_injection flags in test_sandbox_resilience_retro_fixes.py; fixed mypy [no-any-return] in sandbox_module.py:_file_policy; aligned SQLite claim_expires_at comparisons in Sandbox_Queue_DB.py to julianday(). Verified: 63 passed, guard=0, ruff=36/0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 10 conflicting Sandbox Hardening & Resilience PRs (#6039, #5927, #5793, #5635, #5634, #5621, #5397, #4802, #4763, #4757) onto origin/dev, resolved all merge conflicts and cross-PR seams (Postgres/SQLite schema init with Sandbox_Volumes_DB, archive short-write error handling, portable Python 3.12/3.13+ ZIP64 central-directory offset probing, SandboxAdmissionDB lock-order and timestamp alignment with Sandbox_Queue_DB, and shielded archive cancellation drain), regenerated OpenAPI fingerprint, and verified all static ratchets, Go -race tests, and Sandbox pytest suites. ADR required: no — preserves ADR-330 from #5397.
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
