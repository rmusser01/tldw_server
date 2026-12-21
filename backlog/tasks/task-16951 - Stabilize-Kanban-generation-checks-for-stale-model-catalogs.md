---
id: TASK-16951
title: Stabilize Kanban generation checks for stale model catalogs
status: In Progress
labels:
- kanban
- webui
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three KanbanPlayground.generation tests for empty, missing and unavailable model catalogs failed opening the Generate board dialog during RPG release verification. Trace the shared failure on a separate dev branch and correct its cause.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce or deterministically exercise the failure on dev and identify which rendering or readiness condition failed.
- [x] #2 Retain the stale-model guard, disabled action and no-request assertions for all three cases without raising timeouts.
- [ ] #3 Rerun the generation tests, related Kanban suite and applicable static checks, then publish a separate PR against dev.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Isolated branch codex/kanban-generation-readiness. Check the original failure logs and use the existing Vitest and Testing Library setup.
On dev c3d4e5d8ce2, the empty, missing and unavailable cases all failed at line 199 with Unable to find role=dialog. Each DOM snapshot still showed Loading board generation. All three exercise the same React.lazy dialog. The previous timing-dependent run passed the third case when the module finished loading.
Reproduced 3/3 failures by delaying only the first real GenerateBoardDialog transform in a temporary Vite plugin by 3.6 seconds. Waiting for vi.dynamicImportSettled inside React act after the click passed all three with the same delay. No fixed sleep, timeout or mock in the patch. Removed the plugin after the experiment.
ADR assessment. ADR-325 (Docs/ADR/325-frontend-hooks-monolith-and-strict-ts-ratchets.md) governs shared UI checks. No architectural change or new ADR. Plan IMPLEMENTATION_PLAN_kanban_16951.md covers reproduction, correction and verification. Only the shared open helper in KanbanPlayground.generation.test.tsx changes.
The broader run exposed two more readiness issues, tracked in TASK-16951.1, so the final test changes also cover generate() and the owner-scope fixture. After those changes, ./node_modules/.bin/vitest run --maxWorkers=1 kanban in apps/packages/ui passed 90/90 in 12 files, including 11/11 generation and 15/15 owner tests. The original cold test took 12.35 seconds with the existing 15-second test deadline. ESLint and scoped tsc passed on both test files with the workspace Node and React types. Bandit scanned KanbanPlayground with zero Python lines and no findings. Backlog format, ID uniqueness and git diff --check passed.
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
