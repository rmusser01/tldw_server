---
id: TASK-17023
title: Research Radar Phase 5D ranking and Phase 5C review
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17022
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review citation watches, then implement RR-08 opt-in ranking for Updates under Docs/superpowers/plans/2026-12-20-research-radar.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review 5C and address reproducible issues
- [x] #2 Document permission scope, pilot gate and persistence decision
- [x] #3 Support explicit feedback and reset, scoped to the owner and Watchlist
- [x] #4 Compare held-out precision, include private Workspace similarity and novelty, and preserve chronological fallback
- [x] #5 Deliver Updates UI, operator instructions and verification
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/356-research-radar-ranking.md adds durable owner and Watchlist scoped judgments with reversible local, request-only scoring. ADRs 352, 353 and 354 govern identity, frozen selections and private Workspace access. Implementation plan Docs/superpowers/plans/2026-12-20-research-radar.md. No 30-day pilot results supplied, leave the operator gate closed by default.
Review reproduced a duplicate discovery when a new OpenAlex ID reused a non-seed DOI. Keep the unregistered work visible for review and exclude it from eligibility and run alerts. 12 citation integration tests passed. ADR-356 and the Phase 5D stages document feedback erasure, local title-only scoring and the temporal holdout.
The optional experiment compares precision at ten on the 20 most recently discovered judged works against chronological order. It uses 5–30 older labeled works, up to 50 candidates and ten selected private Workspace source titles. Feedback reset, disjoint temporal samples, stable ordering, revocation, invalid embeddings, regressions and purging are covered. Spec review added a no-Workspace grant recheck and conflict eligibility controls. Fast local CI including Ruff and mypy diff checks, repository guards and Bandit passed.
Verification passed: 91 API, ranking and regression cases plus 23 run, briefing and catalog cases including PostgreSQL. 114 unique Vitest cases across the complete and focused runs and six Chromium workflows in each account mode. Fixed and tested the stale date-page error hiding successful ranking results. Scoped ESLint, TypeScript, OpenAPI path and fingerprint checks and local CI passed. Explicit Bandit found no issues in six application and six test files (assertion rule excluded for tests). Local Ruff and mypy versions differ from CI pins. No production activation. Real model latency, quality, real credentials and the 30-day study remain pilot work. See Docs/Design/Research_Radar_Ranking_Pilot.md.
Renumbered from TASK-16939, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Kept conflicting citers in review without duplicate alerts. Added private, resettable per-Watchlist feedback, optional local title ranking with selected Workspace context, explainable components and a held-out precision gate. Date paging and frozen deliveries remain independent. Documented activation and rollback in Docs/Runbooks/research_radar.md.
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
