---
id: TASK-16441
title: Carry the download-artifact v8.0.2 pin through dev
status: Done
labels:
- ci
- dependencies
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Bring Dependabot #5098 through dev as in #5047. The artifact client improves retry behavior without changing the inputs or release process.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All five workflow references pin the verified v8.0.2 commit.
- [x] #2 Workflow contracts pass and all other YAML values remain unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: searched Docs/ADR/README.md. No new decision is needed for a patch-level action pin. No permissions, triggers or publication policy change. Check the upstream tag, compare all workflow inputs, then run the contract suites.
Verified upstream v8.0.2 at 9000827ccba6bdab643e8b6fd33ac0654aef8333. The five replacements preserve every other byte and all parsed inputs. On the original #5098 base 146 workflow tests passed. On dev the initial 437 passes and two failures exposed unrelated unassigned tests. After the TASK-16182 repair all 439 tests passed. No Python changed in the pin commit. Scoped Bandit and Ruff for the associated CI repair found no new diagnostics. No publication or release qualification was run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Pin artifact downloads in shared UI coverage, Jobs, MCP and package workflows to v8.0.2. Carry the upgrade through dev as in #5047. Original #5098 remains a main PR.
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
