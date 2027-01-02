---
id: TASK-17018
title: Implement Research Radar Phase 3 daily reading and evidence cards
status: Done
labels:
- watchlists
- research
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the Phase 2 code on 6cdddd76de0, then implement Stage 3 of Docs/superpowers/plans/2026-12-20-research-radar.md in the same worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review Phase 2, resolve continuity issues and record the ADR assessment.
- [x] #2 Provide localized academic setup, lifecycle and health in Watchlists and Workspace discovery.
- [x] #3 Verify claims against versioned evidence and process budgeted opt-in analysis through Jobs.
- [x] #4 Freeze, deliver and display daily briefings and live updates without duplicate entries.
- [x] #5 Verify integration, regression tests, frontend and production Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow ADR-352, ADR-094, ADR-141, ADR-026 and ADR-025. Assess daily selection ownership against existing occurrence receipts before implementation.
ADR required: yes. Extend the durable monitoring proposal from Docs/ADR/352-research-radar-monitoring-and-identity.md with Docs/ADR/353-research-radar-daily-selection.md for frozen selections, consistent evidence and publication. Follow ADR-094 Jobs authority, ADR-141 Watchlists cadence, ADR-025 model routing and ADR-026 egress.
Phase 2 review found generation-dependent receipts and unpinned analysis opt-in. Reused is_new under the owner lock for the first monitor, separated publication identity from collection, and required an explicit model. Added UI, Jobs, coverage and delivery checks. 263 Watchlists, Notifications and Workflows regression cases passed with two PostgreSQL cases rerun via the repository fixture. Checking integrated database and UI suites.
Setup, reading and Jobs review: fixed zero-budget preservation on schedule edit, historical query attribution, latest evidence title and stale Jobs lease spending. Ran 14 Radar UI tests, Chromium keyboard setup, strict TypeScript and ESLint. Confirmed all 302 reading and adjacent tests across the initial run and three isolated timeout reruns. Fixed a PostgreSQL integer predicate rewritten as a boolean by the shared adapter. Verifying complete backend and static gates.
Collection, cards and delivery: 109/109 Radar tests including PostgreSQL. Follow-up 100-test run after separating services from core passed 99, with only tests/lint/test_layering_contract.py::test_imports_follow_the_layering_contract failing on unrelated pre-existing DB_Management/chacha/persona_state_store.py and VN_Scripts/audio.py. Fixed both Phase 2 Radar edges and left the repository-wide baseline unchanged. Additional 132 setup/adjacent tests across targeted reruns and the mocked Chromium keyboard flow passed. Health now excludes terminal cards from the pending-intent counter. Bandit reported 0 production findings (28 files), 0 test findings (9 files, pytest assert rule excluded).
Final checks: python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_*.py (109 passed). After the dependency cleanup and pending counter fix, reran affected cases across all eight modules including 39 storage, health and card checks on SQLite/PostgreSQL. Feed auto-pause checks passed. python Helper_Scripts/ci/run_local_ci.py --fast --base 6cdddd76de0 --jobs 0 --no-pytest passed on 37 Python files including mypy, Ruff, guards and Bandit. Generated OpenAPI paths and fingerprint twice with identical hashes. Vitest ResearchRadarSetup and ResearchRadarBriefing passed 14/14. Chromium watchlists-demo-readiness with the Research Radar filter passed. External providers and deliveries mocked. The separate layering test has only the two recorded non-Radar failures.
Renumbered from TASK-16933, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed Phase 2 and implemented Phase 3 in codex/research-radar-phase1. Monitor setup, Jobs-backed verified abstract cards, frozen daily selection, evidence reports and receipt-aware retries are behind the existing capability. The default remains disabled. See proposed ADR-353, Docs/Architecture/research.md and the Stage 3 plan. Workspace attachment and its grant checks remain Stage 4.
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
