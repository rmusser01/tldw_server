---
id: TASK-18639
title: 'Consolidate 5 conflicting Security/RLS/DSR/Admin PRs (#5944, #5962, #5963,
  #6044, #5992)'
status: In Progress
labels:
- security
- rls
- dsr
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Consolidate five conflicting, armed Security/RLS/DSR/Admin PRs onto origin/dev into a single clean, verified priority rollup PR: Sync Notes PG forced RLS (#5944), ChaCha study PG isolation & template uniqueness & RLS startup (#5962), ChaCha study DSR preview/export/erasure (#5963), Admin/Billing/Orgs/DSR/Usage/Webhooks retro Important remediations (#6044), and admin_webhooks blocked-owner pause exemption (#5992). ADR required: no (rollup preserves existing ADRs 351 and 364 from constituent PRs without introducing new architectural decisions).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 5 PRs merged cleanly onto origin/dev with zero conflict markers
- [x] #2 Targeted pytest suites (RLS, ChaCha study, DSR, Admin/Billing/Webhooks, Jobs, Sync, CI ratchets) pass
- [x] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, OpenAPI check, backlog format) pass
- [ ] #4 Pre-push code review passes with zero Critical/Important findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Merged 5 conflicting Security/RLS/DSR/Admin PRs (#5944, #5962, #5963, #6044, #5992) onto origin/dev (8bbebe7491a). Fixed schema_bootstrap.py auto-merge indentation seam, regenerated openapi.fingerprint.json (paths=2399, schemas=3640, paths.d.ts OK), and aligned execute_dsr_export + DSR tests with origin/dev's guarded checkpoint update_request_status API (expected_request_type='export'). Verified ruff (39 files, 0 findings), mypy (23 files, 0 new findings), static_lint_suite (117/117), Bandit (0 med/high), backlog format (4/4), and targeted pytest suites (DSR 58 passed / 1 PG-skipped; RLS/Admin/Jobs/Webhooks/ChaCha/Startup suites all pass except pre-existing origin/dev 35-table RLS baseline tracked in PR #5940).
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
