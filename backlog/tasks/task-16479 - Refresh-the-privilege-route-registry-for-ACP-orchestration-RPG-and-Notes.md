---
id: TASK-16479
title: Refresh the privilege route registry for ACP, orchestration, RPG and Notes
status: In Progress
labels:
- tests
- privileges
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore the live route comparison on dev without changing any endpoint or weakening the snapshot assertion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Regenerate the fixture using the repository helper and compare it with the independently collected live registry.
- [x] #2 Verify all privilege tests and confirm the original route assertion passes.
- [x] #3 Keep runtime code and test assertions unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The registry assertion failed on dev 84953f01027 and #4770. Both produced the same live registry. The snapshot omits 29 method and path pairs and the existing admission dependency on seven Notes routes. ADR assessment: no new decision. ADR-017 continues to govern scope semantics. Only the test fixture changes.
The repository generator produced byte-identical output to both live pytest registries. Reviewed all route entries, including all 149 existing method and path pairs. Added 29 operations and recorded the existing Notes admission dependency on seven operations. Before regeneration 62 passed and one failed on #4770. With #5160 and #5711 also present, 84 passed and the same check failed. With this fixture all 48 Privileges tests passed on dev, including the original live comparison. The PR integration is checked separately. No Python changes for Bandit and no runtime or documentation changes. The full repository suite was outside this scoped verification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Regenerated the privilege route fixture to reflect current ACP, orchestration, RPG and Notes behavior. The exact live registry assertion remains unchanged.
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
