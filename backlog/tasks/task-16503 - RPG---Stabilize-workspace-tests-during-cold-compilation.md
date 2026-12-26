---
id: TASK-16503
title: RPG - Stabilize workspace tests during cold compilation
status: Done
labels:
- rpg
- webui
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Investigate the six RpgWorkspace failures seen during TASK-16502. Remove sensitivity to pending render work and incidental reads without relaxing coverage or application and test deadlines.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the timing failure paths and show causal evidence for the six cases.
- [x] #2 Preserve behavior checks and pass the RPG and request timeout suite under cold compilation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-16-rpg-cold-workspace-tests.md. Test harness work only. ADR required: no, no product or architecture contract change.
Testing the impact of chained query notifications, per-keystroke updates, accessibility scans and a poll consuming a one-shot error. ADR assessment follows the existing session and roleplay design. No new durable rule.
All six reproduced using delayed zero-timeout callbacks. At 350 ms note, proposal and state lookups failed, at 650 ms both mechanics cases and chat linking exceeded 15 s. A separate poll before Save consumed the generic 409 and lost the alert. Fixed by flushing dependent queries during mount, routing mock errors by method and path, checking eligibility and avoiding per-key simulation for field setup. All six passed at 650 ms and all 142 tests passed in 146.97 s during a fresh Next compile at unchanged deadlines. Discarded the initial dev build after its CSS scanner saw a removed timing fixture.
Two additional runs passed 6/6 while /rpg and /settings/tldw compiled. The workspace passed 22/22. ESLint, Prettier, scoped TypeScript diagnostics and diff checks passed. Bandit was run from the venv and does not analyze TSX. No Python changed. Evidence and plan results in Docs/superpowers/evidence/TASK-16504/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reproduced six timing failures and a separate stale-note mock race. Stabilized query setup, request matching and form interactions in the test suite. Passed 142 tests under a fresh cold build without extending deadlines.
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
