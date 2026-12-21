---
id: TASK-16943
title: Research Radar Phase 5G review and release evidence
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16942
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Harden the offline Studio prototype and close locally testable gaps in the Radar release plan. Separate verified rehearsal results from outstanding deployment and provider evidence.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce and fix Phase 5G review boundary issues
- [ ] #2 Verify locally testable release gates and provide a repeatable pilot measurement
- [ ] #3 Record remaining gates and decisions without enabling unverified capabilities
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Apply Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md, ADR-165/166 and proposed Radar decisions 343 through 348. No new authority, production persistence or provider boundary.
Manual fallback checked origin/dev and gh pr list across open PRs. Highest published task seen was 16937. Steps: bind review proposals to account and test rechecks, provide a private aggregate pilot assessment, run local regressions and record go/no-go conditions.
Reproduced a previous account proposal displayed under identical local IDs, whitespace aliases bypassing the distinct-source check, and focus loss after acceptance. All 40 prototype cases passed after the fixes. ESLint and strict TS passed. The offline build passed keyboard focus, source invalidation, reset, reload and zero network requests at 390 and 1080 px. Pilot assessment has 21 passing tests including threshold boundaries, missing denominators, privacy and duplicate input. Bandit found no issues (B101 excluded for pytest assertions).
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
