---
id: TASK-16930
title: Implement Research Radar Phase 2 durable Watchlist monitoring
status: In Progress
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 1, record ADR-343 and implement Stage 2 of Docs/superpowers/plans/2026-12-20-research-radar.md in the existing Radar worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record ADR, validate Phase 1 fixes and add owner-scoped migrations and identity reconciliation.
- [x] #2 Collect bounded pages atomically with schedule fencing, replay, baseline and coverage.
- [ ] #3 Expose authorized lifecycle, matches and health behind an off-by-default capability.
- [ ] #4 Verify both supported backends where available, ordinary Watchlist regressions and Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/343-research-radar-monitoring-and-identity.md defines durable identity, monitoring and recovery boundaries under ADRs 003, 018, 026, 141 and 322.
ADR-343 proposed first in 54da4fb4bac. Stage 2.1 red missing store module, then verification on SQLite and the repository isolated PostgreSQL fixture via Docker. Added per-owner aliases, version evidence, membership, intent and per-occurrence checkpoint transactions. Reader preserves unmerged observations and permits empty days only after identity verification. Separate authenticated worker positions survive daily intervals while preview cursors expire. Stage 2.2 red on missing engine and failed recovery cases. Reruns verified non-adjacent repeats, ID conflicts, rollback, concurrent confirmation, stale attachments, cancelled and abandoned runs, post-commit recovery and DST. The worker queue isolates old consumers and keeps the attached schedule generation authoritative.
Stage 2.1 committed as 0811b5a9854. Stage 2.2 reuses Watchlists schedule generation and an isolated Scheduler handler. Decoupled the scheduled slot from the worker day. Fixed abandoned lease refresh, stale attachment rotation, loss of committed page selection and retry exhaustion identified in review. Health preserves failed provider progress and resumes the next occurrence. Scheduler, run and health coverage passed in the focused rerun. Compile, Ruff and mypy diff checks, repo guards and production Bandit passed on the Phase 2 diff.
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
