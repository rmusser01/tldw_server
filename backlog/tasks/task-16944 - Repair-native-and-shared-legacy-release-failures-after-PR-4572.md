---
id: TASK-16944
title: Repair native and shared legacy release failures after PR 4572
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address run 48884142339 on current dev, preserving release coverage and approved-root validation. ADR assessment: follow Docs/ADR/119-audio-pack-local-asset-verification.md; no new architecture decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Windows symlink loops are portable without masking access failures
- [ ] #2 Investigate shared failures and verify full legacy release on the PR head
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: IMPLEMENTATION_PLAN_16944_legacy.md. First batch: WinError 1921 on initial stat only; access denied remains blocking. SystemRoot-only inheritance for isolated migration probes, explicit LF bytes and real v98 upgrade fixture. Three regression failures before repair; macOS Python 3.12 four files 62 passed, targeted recheck 10 passed. Ruff, hooks and shard coverage pass; Bandit excluding B101: six existing test subprocess/XML findings, none in production. Native Windows and full release pending.
Draft PR #5946. Old job 150350311123: seven missing profile table errors reproduced locally, one control passed. Add actual 056/061 MCP prerequisites alongside existing 015/077 for deliberately partial RBAC, session and quota schemas. Full three files: 17 passed. Ruff, diff, hooks clean; Bandit B106 unchanged fake token only. First batch release 50868030674 is not qualification of this follow-up.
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
