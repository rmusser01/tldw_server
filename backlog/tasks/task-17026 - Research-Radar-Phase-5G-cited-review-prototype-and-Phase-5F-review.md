---
id: TASK-17026
title: Research Radar Phase 5G cited review prototype and Phase 5F review
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17025
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review publication trends and implement RR-10 from Docs/superpowers/plans/2026-12-20-research-radar.md. Recheck the separate Claim Ledger roadmap and preserve the release gate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 5F and address reproduced issues
- [x] #2 Check TASK-16534 dependencies and document design, ADR assessment and release boundaries
- [x] #3 Show a selected review, both passages and cited proposed revision in a Studio prototype
- [x] #4 Block stale evidence, prevent implicit writes and test explicit acceptance
- [x] #5 Verify, document and keep release gated until the evidence authority is available
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md (RR-10), design Docs/Design/Research_Radar_Review_Changes.md. ADR required: no. Reuse Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md, Docs/ADR/165-studio-artifact-history.md and Docs/ADR/166-studio-text-history.md. No new persistence or public interface. Checked TASK-16534 at af3b9e67d06 and codex/read-only-claim-ledger at de788f99468. Its owner ledger and comparison designs have not landed here. Keep this a private test prototype with no production writer. First fix the Phase 5F title mismatch, then implement and verify the evidence and acceptance gates.
Reproduced the old Watchlist title on a new observation and fixed both SQL projections. SQLite and PostgreSQL passed. Hypothesis generation exceeded its health check twice under load. Switched the property to a single integer covering every representable UTC microsecond, leaving the assertions and health checks intact. 18 trends and 31 API tests passed. Fast CI passed.
Phase 5F fix 7a38cf56381. Phase 5G started with the missing module failure and passed all 38 prototype cases. Five frontend suites passed 164 tests in total, including Studio and trend regressions. ESLint, strict TS for both new product modules, Ruff and Bandit on the touched Python scope passed (B101 excluded for test assertions). Chromium at 390 and 1080 px confirmed keyboard acceptance, full text, invalidation, dismissal, reset, reload, no horizontal overflow or external requests. Rebuild from the instructions in Docs/Design/Research_Radar_Review_Changes.md. Only synthetic evidence was used. No production route or persistence. Live release depends on server-owned report comparisons and current approval checks.
Renumbered from TASK-16942, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed trend titles across Watchlists and built a standalone Studio comparison prototype. Explicit acceptance rechecks two cited passages and displays the entire revised report in memory. Changed or unavailable evidence withdraws the suggestion and draft. Saved reviews stay untouched.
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
