---
id: TASK-17027
title: Research Radar Phase 5G review and release evidence
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17026
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Harden the offline Studio prototype and close locally testable gaps in the Radar release plan. Separate verified rehearsal results from outstanding deployment and provider evidence.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce and fix Phase 5G review boundary issues
- [x] #2 Verify locally testable release gates and provide a repeatable pilot measurement
- [x] #3 Record remaining gates and decisions without enabling unverified capabilities
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Apply Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md, ADR-165/166 and proposed Radar decisions 352 through 357. No new authority, production persistence or provider boundary.
Manual fallback checked origin/dev and gh pr list across open PRs. Highest published task seen was 16937. Steps: bind review proposals to account and test rechecks, provide a private aggregate pilot assessment, run local regressions and record go/no-go conditions.
Reproduced a previous account proposal displayed under identical local IDs, whitespace aliases bypassing the distinct-source check, and focus loss after acceptance. All 40 prototype cases passed after the fixes. ESLint and strict TS passed. The offline build passed keyboard focus, source invalidation, reset, reload and zero network requests at 390 and 1080 px. Pilot assessment has 21 passing tests including threshold boundaries, missing denominators, privacy and duplicate input. Bandit found no issues (B101 excluded for pytest assertions).
Phase 5G fix a0b4b346e7c. Chromium passed 7/7 in each isolated rehearsal mode with temporary principals. First automatic Next start exceeded 120 s. Starting a separate loopback server and warming /watchlists succeeded. UI runs exposed a 1-second capability wait and a race waiting for the archived revision. Scoped the permanent action checks to the confirmation popup, waited for the revised state and confirmed no early requests. All 160 UI tests passed together. Fast local CI, Backlog checks and ESLint passed. Offline comparisons remain simulated. No real provider requests, credentials, deployment or paid runs authorized by this rehearsal.
481 distinct backend tests passed across runs. Initial run stopped during PostgreSQL temporary database teardown and had one exploration failure with no final traceback. Counted 340 passes outside both affected files. Exploration passed 15/15 on the same seed and in a 124-test batch including the new pilot tests. The remaining 17 Workspace and trend API tests passed separately. Repeat the uninterrupted rehearsal at integration. No live accounts, real assistive technology, provider budget or representative pilot data were available. See the release decision table and operator record.
Renumbered from TASK-16943, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bound offline proposals to their initiating account and kept keyboard focus on the draft. Added private pilot counts, repeatable setup and purge tests and release decisions by phase. Shared rollout and optional providers remain gated on documented deployment and pilot evidence.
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
