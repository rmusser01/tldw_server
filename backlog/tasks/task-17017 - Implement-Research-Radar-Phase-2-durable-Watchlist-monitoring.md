---
id: TASK-17017
title: Implement Research Radar Phase 2 durable Watchlist monitoring
status: Done
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 1, record ADR-352 and implement Stage 2 of Docs/superpowers/plans/2026-12-20-research-radar.md in the existing Radar worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record ADR, validate Phase 1 fixes and add owner-scoped migrations and identity reconciliation.
- [x] #2 Collect bounded pages atomically with schedule fencing, replay, baseline and coverage.
- [x] #3 Expose authorized lifecycle, matches and health behind an off-by-default capability.
- [x] #4 Verify both supported backends where available, ordinary Watchlist regressions and Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/352-research-radar-monitoring-and-identity.md defines durable identity, monitoring and recovery boundaries under ADRs 003, 018, 026, 141 and 322.
ADR-352 proposed first in 54da4fb4bac. Stage 2.1 red missing store module, then verification on SQLite and the repository isolated PostgreSQL fixture via Docker. Added per-owner aliases, version evidence, membership, intent and per-occurrence checkpoint transactions. Reader preserves unmerged observations and permits empty days only after identity verification. Separate authenticated worker positions survive daily intervals while preview cursors expire. Stage 2.2 red on missing engine and failed recovery cases. Reruns verified non-adjacent repeats, ID conflicts, rollback, concurrent confirmation, stale attachments, cancelled and abandoned runs, post-commit recovery and DST. The worker queue isolates old consumers and keeps the attached schedule generation authoritative.
Stage 2.1 committed as 0811b5a9854. Stage 2.2 reuses Watchlists schedule generation and an isolated Scheduler handler. Decoupled the scheduled slot from the worker day. Fixed abandoned lease refresh, stale attachment rotation, loss of committed page selection and retry exhaustion identified in review. Health preserves failed provider progress and resumes the next occurrence. Scheduler, run and health coverage passed in the focused rerun. Compile, Ruff and mypy diff checks, repo guards and production Bandit passed on the Phase 2 diff.
Stage 2.2 committed in 2c3a10cba8b. Stage 2.3 adds nine gated academic operations, manual job checks, health and confirmed purge. Additional worker tests require the full local slot, UTC instant, zone and occurrence identity to be frozen before both scheduled and catch-up queue admission. Verified the Stage 2 command in the plan plus both Research/test_radar modules (185 passed), broader scheduler and API checks (221 passed), and isolated PostgreSQL and old-catalog upgrade checks (6 passed). Suites overlap. Initial Docker skips were rerun with fixture access. Production Bandit and repo checks passed. Local Ruff and mypy differ from CI pins. No live provider requests or production enablement. See Docs/Architecture/research.md for key handling, rollout and limitations. Analysis dispatch, reading UI, delivery and Workspace remain Stages 3 and 4.
Renumbered from TASK-16930, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Phase 2 in the existing Research Radar worktree, starting with proposed ADR-352. Durable Watchlists collect and deduplicate academic evidence with replayable owner-scoped checkpoints, verified identity filters and scheduled recovery. The feature remains off by default until all producers and workers support its queue.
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
