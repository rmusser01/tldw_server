---
id: TASK-45.44.13.20
title: Migrate Chat Workspace inspector permission label
status: Done
labels:
- design-system
- frontend
- chat-workspace
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear the hardcoded Permission denied label in the Chat Workspace inspector under GitHub #1670. Reuse the existing design-system permission-denied state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the registry permission-denied label for an unavailable workspace default.
- [x] #2 Cover permission denial and the existing deleted Persona reason in the rendered inspector.
- [x] #3 Verify the single targeted finding clears and the patch merges cleanly with the open inspector PR.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. This uses the existing permission-denied label from the design-system registry in the inspector.
Verified on remote dev 0ecb786563. The permission-denial assertion failed against the original literal. All 144 focused Chat Workspace, state registry, and verifier tests passed with the registry label. Independent review confirmed the rendered unavailable-assistant behavior. Bandit found zero Python files in the touched TypeScript scope.
The exact verifier inventory cleared only the InspectorRail Permission denied finding. Blocked findings dropped from 26 to 25 for #1670 and from 97 to 96 globally. The full verifier reports 96 blocked findings and 28 stale entries.
The source and regression test hunks merged cleanly in local three-way checks against open PR #3071. The resolved registry label is the same display string. Rendered inspector tests cover permission denial and a deleted Persona.
Shared UI typecheck, scoped ESLint, and whitespace checks passed.
Tracked in [PR #3699](https://github.com/rmusser01/tldw_server/pull/3699).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Chat Workspace inspector looks up its Permission denied status copy in the design-system state registry. Rendered tests verify the unavailable-assistant status and both covered reasons.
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
