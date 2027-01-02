---
id: TASK-17025
title: Research Radar Phase 5F publication trends and Phase 5E review
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17024
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement RR-09 from Docs/superpowers/plans/2026-12-20-research-radar.md in the existing Radar worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 5E and fix reproduced coverage issues
- [x] #2 Record the ADR assessment, design and rollout gate
- [x] #3 Compare equal publication windows with stable counts, shares, contributing papers and coverage warnings
- [x] #4 Provide an opt-in, owner-scoped Reports view with tests
- [x] #5 Verify backfills, citation safeguards, contracts and rollback
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-20-research-radar.md (RR-09). ADR required: yes. Proposed Docs/ADR/357-research-radar-publication-trends.md defines the denominator, publication windows and when comparisons can support a direction. Reuse ADRs 352, 353 and 355. Review journal identity ambiguity first, then implement the opt-in read model, API, Reports view and verification.
Reproduced false DOAJ review readiness across an uncurated arXiv bridge. Blocked review until independent resolution. Added regression coverage, pilot guidance, ADR-357 and staged plan. Checked both coverage suites, lint, formatting and Bandit.
Publication report uses current active topic revisions, UTC days, distinct memberships, complete non-baseline windows and minimum samples of five. Verified SQLite/PostgreSQL, permission boundaries, date stability, retained evidence and citation safeguards. Addressed old-only unresolved works during review. Fast local CI and OpenAPI drift checks passed. Rollout switch RESEARCH_RADAR_TRENDS_ENABLED remains off by default.
Added the Watchlists Reports panel with account-scoped requests, pagination, retained paper inspection and safe source links. Docs/Runbooks/research_radar.md and Docs/API-related/Watchlists_API.md document limits and rollback. Verified 115 focused Python cases including PostgreSQL and SQLite, 236 UI cases, plus the new Chromium Reports scenario in both local fixture account modes. Fast local CI, OpenAPI fingerprint and paths, strict TypeScript, ESLint, Ruff and Bandit passed (test assertions excluded in tests only). No live provider pilot, production authentication, screen reader certification or full repository suite.
Renumbered from TASK-16941, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed local RR-09 and Phase 5E review. Commit cc7194c27e7 prevents unverified alias bridges from qualifying journal evidence. Commit 58c5dfc6344 implements publication comparisons for supported windows. Reports is optional and surfaces the underlying works. Real measurements and rollout approval remain pending. DOAJ remains unregistered.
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
