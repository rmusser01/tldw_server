---
id: TASK-16942
title: Research Radar Phase 5G cited review prototype and Phase 5F review
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16941
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review publication trends and implement RR-10 from Docs/superpowers/plans/2026-12-20-research-radar.md. Recheck the separate Claim Ledger roadmap and preserve the release gate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 5F and address reproduced issues
- [x] #2 Check TASK-16534 dependencies and document design, ADR assessment and release boundaries
- [ ] #3 Show a selected review, both passages and cited proposed revision in a Studio prototype
- [ ] #4 Block stale evidence, prevent implicit writes and test explicit acceptance
- [ ] #5 Verify, document and keep release gated until the evidence authority is available
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md (RR-10), design Docs/Design/Research_Radar_Review_Changes.md. ADR required: no. Reuse Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md, Docs/ADR/165-studio-artifact-history.md and Docs/ADR/166-studio-text-history.md. No new persistence or public interface. Checked TASK-16534 at af3b9e67d06 and codex/read-only-claim-ledger at de788f99468. Its owner ledger and comparison designs have not landed here. Keep this a private test prototype with no production writer. First fix the Phase 5F title mismatch, then implement and verify the evidence and acceptance gates.
Reproduced the old Watchlist title on a new observation and fixed both SQL projections. SQLite and PostgreSQL passed. Hypothesis generation exceeded its health check twice under load. Switched the property to a single integer covering every representable UTC microsecond, leaving the assertions and health checks intact. 18 trends and 31 API tests passed. Fast CI passed.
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
