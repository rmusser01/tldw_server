---
id: TASK-18663
title: Consolidate 10 conflicting Sandbox Hardening and Resilience PRs (6039 5927
  5793 5635 5634 5621 5397 4802 4763 4757)
status: In Progress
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
- [ ] #1 All 10 Sandbox PRs merged cleanly onto origin/dev with conflicts and cross-PR seams resolved
- [ ] #2 OpenAPI fingerprint and paths.d.ts verified
- [ ] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, backlog format ratchet) pass with 0 new findings
- [ ] #4 Sandbox pytest suite, MCP sandbox tests, and tldw-agent Go -race tests pass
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
