---
id: TASK-16935
title: Research Radar Phase 4 authorized Workspace handoff and rehearsal
status: In Progress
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
- [ ] #5 Exercise release gates, document deployment and record limits
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/345-research-radar-workspace-handoff.md defines separate owner-scoped Media and attachment receipts across databases. Follow ADR-145, ADR-026, ADR-343 and ADR-344. Plan Docs/superpowers/plans/2026-12-20-research-radar.md Stage 4.
Phase 3 review found the latest-100 evidence window unsuitable for historical imports, missing UI bounds checks on evidence spans, and stale detail selection risk during navigation. Use exact retained pairs and guard rendering. Proposed ADR-345 covers cross-store recovery.
Phase 4.1 review: pin the current Media document version and exact observation, fence stale leases, recheck permissions before provider refresh, each PDF save and source publication, isolate rejected siblings and send failed source jobs to Workspace recovery. Reuse-only requests remain available at the storage limit. Verified 34 route and receipt tests, 435 Vitest cases, scoped TypeScript and ESLint. Browser pilot uses deterministic principals and loopback databases.
UI handoff and review fixes: scoped confirmation, selected versions, per-paper retry, failed-source recovery in Workspace, bounds-checked highlights and stored evidence inspection. Browser tests exercised old feeds with the feature off and an interrupted handoff in both fixture modes. Manual screen reader and deployed pilot verification remain outstanding.
14 Media handoff tests passed with 14 metadata search cases. Rechecked mixed-case DOI matching, exact arXiv revision, 5+1 batching, failed sibling isolation, legacy preview expiry, confirmed downloads, and visual analysis disabled even under server-wide VLM settings. Guard and scope hardening includes independent receipt recovery at full storage.
Handoff and Workspace API checks passed across SQLite and PostgreSQL (25), as did focused post-review storage, role, schema and purge checks (4). Final metadata search suite passed all 20 cases, including the PostgreSQL fixture rerun. Local fast CI passed compilation, Ruff and mypy diff ratchets, guards and Bandit. A separate Bandit scan covered 16 production and 6 test files, with B101 excluded only for pytest assertions. Both scans found zero new issues. Regenerated OpenAPI path union and fingerprint.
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
