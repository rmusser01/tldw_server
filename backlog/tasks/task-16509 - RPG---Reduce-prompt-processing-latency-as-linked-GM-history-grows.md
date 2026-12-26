---
id: TASK-16509
title: RPG - Reduce prompt processing latency as linked GM history grows
status: Done
labels:
- rpg
- performance
- chat
dependencies:
- TASK-16506
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16506 eliminated client aborts, but 786 and 1171 token turns took 12.626 and 18.587 seconds in Chrome. Model prompt processing accounted for 9.968 and 10.621 seconds. Separate cold prefix evaluation, queue time and repeated GM instructions on 9931. Preserve the saved roleplay history, current session context and strict GM response contract.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Compare model timings and cache hits for multiple cold and warm turns using the same committed gameplay state and provider.
- [x] #2 Evaluate ways to reduce repeated prompt work toward a sub-10-second response without dropping game context or weakening the saved-turn contract.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Observed after TASK-16505, TASK-16507 and TASK-16508. See Docs/superpowers/evidence/TASK-16506/README.md. The model endpoint and server cache configuration were left unchanged.
Plan Docs/superpowers/plans/2026-12-16-rpg-gm-prefix-reuse.md. Check repeated GM instructions and where the first changed token appears as the latest game state is attached. ADR required: no. Preserve explicit linked context, history and publication boundaries under proposed ADR-346 and ADR-347.
Baseline on 9931: same-state consecutive turns grew from 763 to 1865 input tokens by turn four. The fourth processed 930 tokens versus 4 on exact replay. The saved WebUI actions repeat the full output schema. The transient state before an action also invalidates that action on the next turn. Verify model-only projection with property and saved-turn tests.
Controlled comparison on the same state and port 9931 reduced fourth-turn inputs from 1865 to 1051 and evaluated tokens from 930 to 419. Kept the state, one schema per distinct set of directions, every action, roll and evidence line, and the original scan history. One cold diagnostic response missed the strict check, followed by nine successful repeat probes. No latency guarantee for cold starts. All 351 RPG and saved-turn tests passed. Scoped Ruff passed and Bandit found nothing new. Evidence and plan results in Docs/superpowers/evidence/TASK-16510/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the saved conversation intact while reusing GM directions and moving changing state behind the stable action. The fourth advancing prompt took 2.435 seconds to process compared with 4.089 before.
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
