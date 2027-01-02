---
id: TASK-17019
title: Research Radar Phase 4 authorized Workspace handoff and rehearsal
status: Done
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 3 at d5e2a762955 and implement Stage 4 of Docs/superpowers/plans/2026-12-20-research-radar.md in the existing worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 3 and record ADR assessment
- [x] #2 Recover permitted papers through current Discovery and Media policies with owner-scoped receipts
- [x] #3 Reauthorize and attach Workspace sources exactly once with individual outcomes
- [x] #4 Provide accessible confirmation and retry in Watchlists
- [x] #5 Exercise release gates, document deployment and record limits
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/354-research-radar-workspace-handoff.md defines separate owner-scoped Media and attachment receipts across databases. Follow ADR-145, ADR-026, ADR-352 and ADR-353. Plan Docs/superpowers/plans/2026-12-20-research-radar.md Stage 4.
Phase 3 review found the latest-100 evidence window unsuitable for historical imports, missing UI bounds checks on evidence spans, and stale detail selection risk during navigation. Use exact retained pairs and guard rendering. Proposed ADR-354 covers cross-store recovery.
Phase 4.1 review: pin the current Media document version and exact observation, fence stale leases, recheck permissions before provider refresh, each PDF save and source publication, isolate rejected siblings and send failed source jobs to Workspace recovery. Reuse-only requests remain available at the storage limit. Verified 34 route and receipt tests, 435 Vitest cases, scoped TypeScript and ESLint. Browser pilot uses deterministic principals and loopback databases.
UI handoff and review fixes: scoped confirmation, selected versions, per-paper retry, failed-source recovery in Workspace, bounds-checked highlights and stored evidence inspection. Browser tests exercised old feeds with the feature off and an interrupted handoff in both fixture modes. Manual screen reader and deployed pilot verification remain outstanding.
14 Media handoff tests passed with 14 metadata search cases. Rechecked mixed-case DOI matching, exact arXiv revision, 5+1 batching, failed sibling isolation, legacy preview expiry, confirmed downloads, and visual analysis disabled even under server-wide VLM settings. Guard and scope hardening includes independent receipt recovery at full storage.
Handoff and Workspace API checks passed across SQLite and PostgreSQL (25), as did focused post-review storage, role, schema and purge checks (4). Final metadata search suite passed all 20 cases, including the PostgreSQL fixture rerun. Local fast CI passed compilation, Ruff and mypy diff ratchets, guards and Bandit. A separate Bandit scan covered 16 production and 6 test files, with B101 excluded only for pytest assertions. Both scans found zero new issues. Regenerated OpenAPI path union and fingerprint.
Local candidate bc12b547bbe in codex/research-radar-phase1. Broader Watchlists, Radar and Discovery regression run passed 132 tests. Separate focused reruns above overlap that suite. In the two-slot fixture the repeated record produced one then zero new memberships. Keyboard retry after a lost reply kept one ready source. Second-owner reads and import returned 404. Playwright passed in single and multi-user fixture modes and all six Watchlists demo scenarios passed after one cold-compile timeout was rerun. See Docs/Runbooks/research_radar.md and the Stage 4 acceptance table.
Local implementation only. No production changes, live provider or paid model use. Browser authentication, shares, grants and quotas used fixtures. Real pilot A1-A7 across both authentication modes, manual screen reader, fleet migration, provider totals, two real daily slots, restart and operational cost and latency measurements remain release gates. Explicit destination each time. The independent stores cannot atomically serialize AuthNZ changes with Workspace writes.
TASK-17028 rehearsed f5a6dbeffd4 locally on 2026-12-21 with real JWT and single-user key authentication and temporary SQLite catalogs. Owner isolation, confirmed handoff retry after process restart, role revocation and disabled-mode feed reads passed. Source text was available while chunking remained pending. See Docs/Runbooks/research_radar_rehearsal_2026-12-21.md for exact evidence and remaining gates. Pilot prepared with no live schedule.
TASK-17029 follow-up on a2dc28b385f. An isolated pre-Radar SQLite upgrade and restored copy each admitted the old scheduled feed and ingested one offline item. Confirmed schedule rotation, stale generation rejection, mid-page process recovery with 3 works and 4 observations, and direct local vector retrieval with a version-pinned retry. See Docs/Runbooks/research_radar_rehearsal_2026-12-21.md. Fleet verification, elapsed slots, 48-hour return, delivery receipts, screen-reader acceptance and an approved pilot remain open. Pilot paused.
Renumbered from TASK-16935, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed Phase 3. Added authorized handoff from retained versions with guarded PDF retrieval, separate recoverable Media and Workspace receipts, version checks at publication, accessible per-paper recovery, an exact evidence endpoint, tests and deployment guidance. Proposed ADR-354. Local implementation verified. Production release pending pilot gates.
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
